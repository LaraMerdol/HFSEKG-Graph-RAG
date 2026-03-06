# main.py (Example usage script)

from dotenv import load_dotenv

from Engine import GraphRAGEngine
from GraphRag import GraphRAGConfig, SearchStrategy


def main():
    """Example of how to use the GraphRAG engine (chunk vector search + graph expansion)."""
    load_dotenv()

    # Initialize config from .env (NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD)
    config = GraphRAGConfig()

    # Create engine
    rag = GraphRAGEngine(config)

    try:
        # Example 1: Basic query
        print("\n" + "=" * 60)
        print("EXAMPLE 1: Basic Query")
        print("=" * 60)

        result = rag.query(
            "Find me models for vulnerability detection in Python",
            strategy=SearchStrategy.HYBRID
        )

        print(f"Query: {result['query']}")
        print(f"Strategy: {result['strategy']}")
        print(f"Explanation:\n{result['explanation']}")

        if result["models"]:
            print("\nTop model details:")
            top_model = result["models"][0]
            for key, value in top_model.items():
                if key != "expanded_context" and value is not None and value != "":
                    print(f"  {key}: {value}")

            # Optional: print evidence chunks if you included them in ChunkSemanticSearch
            if "evidence" in top_model and top_model["evidence"]:
                print("\nTop evidence chunks:")
                for i, ev in enumerate(top_model["evidence"], 1):
                    print(f"  {i}) score={ev.get('score'):.4f} field={ev.get('field')}")
                    print(f"     {ev.get('text')[:200]}...")

        # Example 2: Task-specific recommendation
        print("\n" + "=" * 60)
        print("EXAMPLE 2: Task-Specific Recommendation")
        print("=" * 60)

        task_result = rag.recommend_for_task(
            "bug detection and vulnerability analysis",
            se_activity="code review"
        )

        print(f"Task: {task_result['task']}")
        print(f"SE Activity: {task_result['se_activity']}")
        print(f"Explanation:\n{task_result['explanation']}")

        # Example 3: Compare models if we have IDs
        if result["models"] and len(result["models"]) >= 2:
            print("\n" + "=" * 60)
            print("EXAMPLE 3: Model Comparison")
            print("=" * 60)

            model_ids = [m["id"] for m in result["models"][:2] if "id" in m]
            if len(model_ids) == 2:
                comparison = rag.compare_models(model_ids)
                print(f"Compared {len(comparison['models'])} models")
                if comparison.get("relationships"):
                    print(f"Found relationship types: {list(comparison['relationships'].keys())}")
            else:
                print("Not enough valid model IDs returned to compare.")

    finally:
        rag.close()


if __name__ == "__main__":
    main()