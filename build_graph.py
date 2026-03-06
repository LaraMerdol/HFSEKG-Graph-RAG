"""
Script to build Neo4j graph from collected Hugging Face data.

This script uses the modularized HFRetrival to collect data,
then builds the knowledge graph in Neo4j.
"""

import sys
import logging
import json
from pathlib import Path

# Add parent directory to path for imports
repo_root = str(Path(__file__).parent.parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from HFSEKGBuilder import Neo4jGraphBuilder
from data_manager import DataStructure

def load_data_from_files(output_dir: str) -> DataStructure:
    """
    Load previously saved data from JSON files.

    Args:
        output_dir (str): Directory containing JSON files

    Returns:
        DataStructure: Populated data structure
    """
    logging.info(f"Loading data from {output_dir}...")
    
    data_structure = DataStructure()
    
    # Define file mappings
    entity_mappings = {
        'tasks': 'processed_tasks',
        'models': 'processed_models',
        'datasets': 'processed_datasets',
        'spaces': 'processed_spaces',
        'papers': 'processed_papers',
        # 'collections': 'processed_collections',
        # 'users': 'processed_users',
        # 'orgs': 'processed_orgs',
    }
    
    relation_mappings = {
        'model_definedFor_task': 'model_definedFor_task',
        'model_adapter_model': 'model_adapter_model',
        'model_finetune_model': 'model_finetune_model',
        'model_merge_model': 'model_merge_model',
        'model_quantized_model': 'model_quantized_model',
        'model_trainedOrFineTunedOn_dataset': 'model_trainedOrFineTunedOn_dataset',
        'model_cite_paper': 'model_cite_paper',
        'dataset_definedFor_task': 'dataset_definedFor_task',
        'dataset_cite_paper': 'dataset_cite_paper',
        'space_use_model': 'space_use_model',
        'space_use_dataset': 'space_use_dataset',
        # 'collection_contain_model': 'collection_contain_model',
        # 'collection_contain_dataset': 'collection_contain_dataset',
        # 'collection_contain_space': 'collection_contain_space',
        # 'collection_contain_paper': 'collection_contain_paper',
        # 'user_publish_model': 'user_publish_model',
        # 'user_publish_dataset': 'user_publish_dataset',
        # 'user_publish_space': 'user_publish_space',
        # 'user_publish_paper': 'user_publish_paper',
        # 'user_own_collection': 'user_own_collection',
        # 'user_like_model': 'user_like_model',
        # 'user_like_dataset': 'user_like_dataset',
        # 'user_like_space': 'user_like_space',
        # 'user_follow_user': 'user_follow_user',
        # 'user_affiliatedWith_org': 'user_affiliatedWith_org',
        # 'user_follow_org': 'user_follow_org',
        # 'org_publish_model': 'org_publish_model',
        # 'org_publish_dataset': 'org_publish_dataset',
        # 'org_publish_space': 'org_publish_space',
        # 'org_own_collection': 'org_own_collection',
    }
    
    # Load entities
    for file_name, attr_name in entity_mappings.items():
        file_path = Path(output_dir) / f"{file_name}.json"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                setattr(data_structure, attr_name, data)
                logging.info(f"Loaded {len(data)} {file_name}")
    
    # Load relations
    for file_name, attr_name in relation_mappings.items():
        file_path = Path(output_dir) / f"{file_name}.json"
        if file_path.exists():
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                setattr(data_structure, attr_name, data)
                logging.info(f"Loaded {len(data)} {file_name}")
    
    return data_structure


def main():
    """Main execution function."""
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print("\n=== Hugging Face Knowledge Graph Builder ===\n")
    
    # Look for latest output directory
    latest_output_dir = "C:\\Users\\laram\\Desktop\\HFSEKG-Graph-RAG\\HFSEKG"

    print("\n=== Connecting to Neo4j ===\n")
    
    try:
        # Neo4j connection parameters
        neo4j_uri = input("Neo4j URI (default: bolt://localhost:7687): ").strip()
        if not neo4j_uri:
            neo4j_uri = "bolt://localhost:7687"
        
        neo4j_user = input("Neo4j username (default: neo4j): ").strip()
        if not neo4j_user:
            neo4j_user = "neo4j"
        
        neo4j_pass = input("Neo4j password (default: password): ").strip()
        if not neo4j_pass:
            neo4j_pass = "01234567"
        
        # Build graph
        builder = Neo4jGraphBuilder(uri=neo4j_uri, username=neo4j_user, password=neo4j_pass)
        
        try:
            data_structure = load_data_from_files(latest_output_dir)
            print("\nBuilding graph...")
            builder.build_graph(data_structure, clear_first=True)
            print("\n✓ Graph built successfully!")
            
        finally:
            builder.close()
    
    except Exception as e:
        logging.error(f"Error building graph: {e}")
        print(f"\n✗ Error: {e}")
        print("\nMake sure Neo4j is running!")
        print("Common solutions:")
        print("1. Start Neo4j with: neo4j start")
        print("2. Check Neo4j browser at: http://localhost:7474")
        print("3. Verify credentials in Neo4j")
        raise


if __name__ == "__main__":
    main()
