from typing import List, Dict, Any, Optional

from GraphRag import GraphRAGConfig, Neo4jConnection, SearchStrategy
from GraphTraversal import GraphTraversal
from ChunkSemanticSearch import ChunkSemanticSearch


class GraphRAGEngine:
    """Main GraphRAG engine (Chunk vector search + graph expansion)."""

    def __init__(self, config: GraphRAGConfig):
        self.config = config
        self.neo4j = Neo4jConnection(config)

        # Chunk-based semantic search (Neo4jVector + HuggingFaceEmbeddings)
        # NOTE: this searches Chunk nodes, not Model nodes.
        self.chunk_search = ChunkSemanticSearch(
            neo4j_url=config.neo4j_uri,
            neo4j_user=config.neo4j_user,
            neo4j_password=config.neo4j_password,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            index_name="chunk_embedding_index",
        )

        self.graph_traversal = GraphTraversal(self.neo4j)

    def query(self, user_query: str, strategy: SearchStrategy = SearchStrategy.HYBRID) -> Dict[str, Any]:
        results: Dict[str, Any] = {
            "query": user_query,
            "strategy": strategy.value,
            "models": [],
            "related_entities": [],
            "explanation": ""
        }

        if strategy == SearchStrategy.GRAPH_FIRST:
            # Graph-based recommendations only
            results["models"] = self.graph_traversal.get_model_recommendations(user_query)

        else:
            # VECTOR_FIRST or HYBRID both start from chunk semantic search
            top_k_chunks = 20 if strategy == SearchStrategy.VECTOR_FIRST else 25
            top_k_models = 5 if strategy == SearchStrategy.VECTOR_FIRST else 10

            candidates = self.chunk_search.top_models_from_chunks(
                user_query,
                k_chunks=top_k_chunks,
                top_models=top_k_models
            )

            # expand graph context for top few
            for m in candidates[:3]:
                ctx = self.neo4j.get_model_context(m["id"], depth=1)
                if ctx:
                    m["expanded_context"] = ctx.get("context", [])[:5]

            results["models"] = candidates

        results["explanation"] = self._generate_explanation(results)
        return results

    def _generate_explanation(self, results: Dict[str, Any]) -> str:
        if not results["models"]:
            return "No relevant models found for your query. Try broadening your search or using different keywords."

        explanation = f"Found {len(results['models'])} relevant models based on your query.\n\n"
        top_model = results["models"][0]

        model_name = top_model.get("model_name") or top_model.get("name") or top_model.get("id", "Unknown")
        explanation += f"**Top Recommendation**: {model_name}\n"

        if "semantic_score" in top_model:
            explanation += f"Relevance Score: {top_model['semantic_score']:.2f}\n"

        if "se_task" in top_model and top_model["se_task"]:
            explanation += f"SE Task: {top_model['se_task']}\n"

        if "expanded_context" in top_model and top_model["expanded_context"]:
            explanation += f"\nThis model has {len(top_model['expanded_context'])} direct relationships in the knowledge graph.\n"

        if len(results["models"]) > 1:
            explanation += "\n**Other relevant models**:\n"
            for i, model in enumerate(results["models"][1:3], 2):
                name = model.get("model_name") or model.get("name") or model.get("id", "Unknown")
                explanation += f"{i}. {name}\n"

        return explanation

    def recommend_for_task(self, task_description: str, se_activity: Optional[str] = None) -> Dict[str, Any]:
        enhanced_query = f"{task_description} for {se_activity}" if se_activity else task_description

        results = self.query(enhanced_query, SearchStrategy.HYBRID)
        graph_recommendations = self.graph_traversal.get_model_recommendations(task_description)

        return {
            "task": task_description,
            "se_activity": se_activity,
            "recommendations": results["models"],
            "graph_verified": graph_recommendations[:3],
            "explanation": results["explanation"]
        }

    def get_model_details(self, model_id: str) -> Dict[str, Any]:
        query = """
        MATCH (m:Model {id: $model_id})
        OPTIONAL MATCH (m)-[r]-(connected)
        RETURN m as model,
               collect(DISTINCT {
                   relationship: type(r),
                   node: properties(connected),
                   node_type: labels(connected)[0]
               }) as relationships
        """
        result = self.neo4j.execute_query(query, {"model_id": model_id})
        return result[0] if result else {"error": "Model not found"}

    def compare_models(self, model_ids: List[str]) -> Dict[str, Any]:
        comparison: Dict[str, Any] = {
            "models": [],
            "common_datasets": [],
            "common_tasks": [],
            "relationships": {}
        }

        for model_id in model_ids:
            details = self.get_model_details(model_id)
            if "model" in details:
                comparison["models"].append(details["model"])

                for rel in details.get("relationships", []):
                    rel_type = rel["relationship"]
                    comparison["relationships"].setdefault(rel_type, []).append({
                        "model": model_id,
                        "node": rel["node"]
                    })

        return comparison

    def close(self):
        self.neo4j.close()