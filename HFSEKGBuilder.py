"""
Neo4j Graph Builder for Hugging Face Knowledge Graph.

Builds a knowledge graph in Neo4j by creating nodes for all entities
and relationships between them.
"""

import logging
from typing import Dict, List, Any, Optional

from neo4j import GraphDatabase, Session
from neo4j.exceptions import ServiceUnavailable, ConstraintError

from data_manager import DataStructure


class Neo4jGraphBuilder:
    """
    Builder class for constructing Neo4j knowledge graph.

    Creates nodes and relationships in a local or remote Neo4j database
    from the collected Hugging Face Hub data.
    """

    def __init__(self, uri: str = "bolt://localhost:7687", 
                 username: str = "neo4j", 
                 password: str = "password"):
        """
        Initialize Neo4j graph builder.

        Args:
            uri (str): Neo4j connection URI (default: local instance)
            username (str): Neo4j username (default: neo4j)
            password (str): Neo4j password (default: password)

        Raises:
            ServiceUnavailable: If Neo4j is not running or connection fails
        """
        self.uri = uri
        self.username = username
        self.password = password
        self.driver = None
        self.session = None
        
        try:
            self.driver = GraphDatabase.driver(uri, auth=(username, password))
            # Test connection
            with self.driver.session() as test_session:
                test_session.run("RETURN 1")
            logging.info(f"Successfully connected to Neo4j at {uri}")
        except ServiceUnavailable:
            logging.error(f"Failed to connect to Neo4j at {uri}")
            logging.error("Make sure Neo4j is running on your system")
            raise

    def close(self):
        """Close the Neo4j driver connection."""
        if self.driver:
            self.driver.close()
            logging.info("Closed Neo4j connection")

    def clear_database(self):
        """
        Clear all nodes and relationships from the database.

        WARNING: This deletes all data in the database!
        """
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            logging.info("Cleared all nodes and relationships from database")

    def create_constraints_and_indexes(self):
        """Create constraints and indexes for better performance."""
        with self.driver.session() as session:
            # Create unique constraints
            constraints = [
                "CREATE CONSTRAINT task_id IF NOT EXISTS FOR (t:Task) REQUIRE t.id IS UNIQUE",
                "CREATE CONSTRAINT model_id IF NOT EXISTS FOR (m:Model) REQUIRE m.id IS UNIQUE",
                "CREATE CONSTRAINT dataset_id IF NOT EXISTS FOR (d:Dataset) REQUIRE d.id IS UNIQUE",
                "CREATE CONSTRAINT space_id IF NOT EXISTS FOR (s:Space) REQUIRE s.id IS UNIQUE",
                "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
                "CREATE CONSTRAINT collection_slug IF NOT EXISTS FOR (c:Collection) REQUIRE c.slug IS UNIQUE",
                "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
                "CREATE CONSTRAINT org_id IF NOT EXISTS FOR (o:Organization) REQUIRE o.id IS UNIQUE",
            ]
            
            for constraint in constraints:
                try:
                    session.run(constraint)
                    logging.info(f"Created constraint: {constraint.split('FOR')[1][:30]}")
                except Exception as e:
                    logging.debug(f"Constraint may already exist: {e}")

    def create_task_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Task nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing tasks
        """
        logging.info(f"Creating {len(data_structure.processed_tasks)} Task nodes...")
        
        for task in data_structure.processed_tasks:
            session.run(
                "CREATE (t:Task {id: $id, label: $label})",
                id=task['id'],
                label=task['label']
            )

    def create_model_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Model nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing models
        """
        logging.info(f"Creating {len(data_structure.processed_models)} Model nodes...")
        
        for model in data_structure.processed_models:
            session.run(
                """CREATE (m:Model {
                    id: $id,
                    name: $name,
                    createdAt: $createdAt,
                    lastModified: $lastModified,
                    downloads: $downloads,
                    likes: $likes,
                    region: $region,
                    license: $license,
                    description: $description
                })""",
                id=model['id'],
                name=model.get('name'),
                createdAt=model.get('createdAt'),
                lastModified=model.get('lastModified'),
                downloads=model.get('downloads', 0),
                likes=model.get('likes', 0),
                region=model.get('region'),
                license=model.get('license'),
                description=model.get('description')
            )

    def create_dataset_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Dataset nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing datasets
        """
        logging.info(f"Creating {len(data_structure.processed_datasets)} Dataset nodes...")
        
        for dataset in data_structure.processed_datasets:
            session.run(
                """CREATE (d:Dataset {
                    id: $id,
                    name: $name,
                    createdAt: $createdAt,
                    lastModified: $lastModified,
                    downloads: $downloads,
                    likes: $likes,
                    license: $license,
                    size: $size,
                    description: $description
                })""",
                id=dataset['id'],
                name=dataset.get('name'),
                createdAt=dataset.get('createdAt'),
                lastModified=dataset.get('lastModified'),
                downloads=dataset.get('downloads', 0),
                likes=dataset.get('likes', 0),
                license=dataset.get('license'),
                size=dataset.get('size'),
                description=dataset.get('description')
            )

    def create_space_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Space nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing spaces
        """
        logging.info(f"Creating {len(data_structure.processed_spaces)} Space nodes...")
        
        for space in data_structure.processed_spaces:
            session.run(
                """CREATE (s:Space {
                    id: $id,
                    name: $name,
                    createdAt: $createdAt,
                    lastModified: $lastModified,
                    likes: $likes
                })""",
                id=space['id'],
                name=space.get('name'),
                createdAt=space.get('createdAt'),
                lastModified=space.get('lastModified'),
                likes=space.get('likes', 0)
            )

    def create_paper_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Paper nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing papers
        """
        logging.info(f"Creating {len(data_structure.processed_papers)} Paper nodes...")
        
        for paper in data_structure.processed_papers:
            session.run(
                """CREATE (p:Paper {
                    id: $id,
                    title: $title,
                    publishedAt: $publishedAt,
                    summary: $summary,
                    upvotes: $upvotes
                })""",
                id=paper['id'],
                title=paper.get('title'),
                publishedAt=paper.get('publishedAt'),
                summary=paper.get('summary'),
                upvotes=paper.get('upvotes', 0)
            )

    def create_collection_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Collection nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing collections
        """
        logging.info(f"Creating {len(data_structure.processed_collections)} Collection nodes...")
        
        for collection in data_structure.processed_collections:
            session.run(
                """CREATE (c:Collection {
                    slug: $slug,
                    title: $title,
                    upvotes: $upvotes,
                    description: $description
                })""",
                slug=collection['slug'],
                title=collection.get('title'),
                upvotes=collection.get('upvotes', 0),
                description=collection.get('description')
            )

    def create_user_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create User nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing users
        """
        logging.info(f"Creating {len(data_structure.processed_users)} User nodes...")
        created = 0
        skipped = 0
        
        for user in data_structure.processed_users:
            try:
                session.run(
                    """CREATE (u:User {
                        id: $id,
                        fullname: $fullname
                    })""",
                    id=user['id'],
                    fullname=user.get('fullname')
                )
                created += 1
            except ConstraintError:
                skipped += 1
                logging.debug(f"User {user['id']} already exists, skipping")
        
        if created > 0 or skipped > 0:
            logging.info(f"User nodes: {created} created, {skipped} skipped (already exist)")

    def create_org_nodes(self, session: Session, data_structure: DataStructure):
        """
        Create Organization nodes in Neo4j.

        Args:
            session (Session): Neo4j session
            data_structure (DataStructure): Data containing organizations
        """
        logging.info(f"Creating {len(data_structure.processed_orgs)} Organization nodes...")
        created = 0
        skipped = 0
        
        for org in data_structure.processed_orgs:
            try:
                session.run(
                    """CREATE (o:Organization {
                        id: $id,
                        fullname: $fullname
                    })""",
                    id=org['id'],
                    fullname=org.get('fullname')
                )
                created += 1
            except ConstraintError:
                skipped += 1
                logging.debug(f"Organization {org['id']} already exists, skipping")
        
        if created > 0 or skipped > 0:
            logging.info(f"Organization nodes: {created} created, {skipped} skipped (already exist)")

    def create_all_nodes(self, data_structure: DataStructure):
        """
        Create all entity nodes in Neo4j.

        Args:
            data_structure (DataStructure): Complete data structure with all entities
        """
        logging.info("Creating all nodes in Neo4j...")
        
        with self.driver.session() as session:
            #self.create_task_nodes(session, data_structure)
            #self.create_model_nodes(session, data_structure)
            #
            # self.create_dataset_nodes(session, data_structure)
            #self.create_space_nodes(session, data_structure)
            #self.create_paper_nodes(session, data_structure)
            #self.create_collection_nodes(session, data_structure)
            #self.create_user_nodes(session, data_structure)
            self.create_org_nodes(session, data_structure)
        
        logging.info("Successfully created all nodes")

    def create_relationship(self, session: Session, relationship_data: List[Dict], 
                           rel_name: str, from_key: str, to_key: str,
                           from_label: str, to_label: str):
        """
        Create relationships between nodes.

        Args:
            session (Session): Neo4j session
            relationship_data (List[Dict]): List of relationship dictionaries
            rel_name (str): Name of the relationship
            from_key (str): Key for source node ID in relationship dict
            to_key (str): Key for target node ID in relationship dict
            from_label (str): Label of source node type
            to_label (str): Label of target node type
        """
        count = 0
        skipped = 0
        
        for rel in relationship_data:
            try:
                from_id = rel.get(from_key)
                to_id = rel.get(to_key)
                
                if from_id and to_id:
                    query = f"""
                    MATCH (a:{from_label} {{id: $from_id}})
                    MATCH (b:{to_label} {{id: $to_id}})
                    CREATE (a)-[:{rel_name}]->(b)
                    """
                    session.run(query, from_id=from_id, to_id=to_id)
                    count += 1
            except Exception as e:
                skipped += 1
                logging.debug(f"Failed to create {rel_name} relationship: {e}")
        
        if count > 0 or skipped > 0:
            logging.info(f"Created {count} {rel_name} relationships ({skipped} skipped)")

    def create_all_relationships(self, data_structure: DataStructure):
        """
        Create all relationships in Neo4j.

        Args:
            data_structure (DataStructure): Complete data structure with all relationships
        """
        logging.info("Creating all relationships in Neo4j...")
        
        with self.driver.session() as session:
            # Model relationships
            self.create_relationship(session, data_structure.model_definedFor_task,
                                   "DEFINED_FOR", "model_id", "task_id", "Model", "Task")
            self.create_relationship(session, data_structure.model_adapter_model,
                                   "IS_ADAPTER_OF", "model_id", "base_model_id", "Model", "Model")
            self.create_relationship(session, data_structure.model_finetune_model,
                                   "IS_FINETUNED_FROM", "model_id", "base_model_id", "Model", "Model")
            self.create_relationship(session, data_structure.model_merge_model,
                                   "IS_MERGE_OF", "model_id", "base_model_id", "Model", "Model")
            self.create_relationship(session, data_structure.model_quantized_model,
                                   "IS_QUANTIZED_FROM", "model_id", "base_model_id", "Model", "Model")
            self.create_relationship(session, data_structure.model_trainedOrFineTunedOn_dataset,
                                   "TRAINED_ON", "model_id", "dataset_id", "Model", "Dataset")
            self.create_relationship(session, data_structure.model_cite_paper,
                                   "CITES", "model_id", "arxiv_id", "Model", "Paper")

            # Dataset relationships
            self.create_relationship(session, data_structure.dataset_definedFor_task,
                                   "DEFINED_FOR", "dataset_id", "task_id", "Dataset", "Task")
            self.create_relationship(session, data_structure.dataset_cite_paper,
                                   "CITES", "dataset_id", "arxiv_id", "Dataset", "Paper")

            # Space relationships
            self.create_relationship(session, data_structure.space_use_model,
                                   "USES_MODEL", "space_id", "model_id", "Space", "Model")
            self.create_relationship(session, data_structure.space_use_dataset,
                                   "USES_DATASET", "space_id", "dataset_id", "Space", "Dataset")

            # Collection relationships
            self.create_relationship(session, data_structure.collection_contain_model,
                                   "CONTAINS", "collection_slug", "model_id", "Collection", "Model")
            self.create_relationship(session, data_structure.collection_contain_dataset,
                                   "CONTAINS", "collection_slug", "dataset_id", "Collection", "Dataset")
            self.create_relationship(session, data_structure.collection_contain_space,
                                   "CONTAINS", "collection_slug", "space_id", "Collection", "Space")
            self.create_relationship(session, data_structure.collection_contain_paper,
                                   "CONTAINS", "collection_slug", "paper_id", "Collection", "Paper")

            # User relationships
            self.create_relationship(session, data_structure.user_publish_model,
                                   "PUBLISHED", "user_id", "model_id", "User", "Model")
            self.create_relationship(session, data_structure.user_publish_dataset,
                                   "PUBLISHED", "user_id", "dataset_id", "User", "Dataset")
            self.create_relationship(session, data_structure.user_publish_space,
                                   "PUBLISHED", "user_id", "space_id", "User", "Space")
            self.create_relationship(session, data_structure.user_publish_paper,
                                   "PUBLISHED", "user_id", "paper_id", "User", "Paper")
            self.create_relationship(session, data_structure.user_own_collection,
                                   "OWNS", "user_id", "collection_slug", "User", "Collection")
            self.create_relationship(session, data_structure.user_like_model,
                                   "LIKES", "user_id", "model_id", "User", "Model")
            self.create_relationship(session, data_structure.user_like_dataset,
                                   "LIKES", "user_id", "dataset_id", "User", "Dataset")
            self.create_relationship(session, data_structure.user_like_space,
                                   "LIKES", "user_id", "space_id", "User", "Space")
            self.create_relationship(session, data_structure.user_follow_user,
                                   "FOLLOWS", "follower_id", "followee_id", "User", "User")
            self.create_relationship(session, data_structure.user_affiliatedWith_org,
                                   "AFFILIATED_WITH", "user_id", "org_id", "User", "Organization")
            self.create_relationship(session, data_structure.user_follow_org,
                                   "FOLLOWS", "user_id", "org_id", "User", "Organization")

            # Organization relationships
            self.create_relationship(session, data_structure.org_publish_model,
                                   "PUBLISHED", "org_id", "model_id", "Organization", "Model")
            self.create_relationship(session, data_structure.org_publish_dataset,
                                   "PUBLISHED", "org_id", "dataset_id", "Organization", "Dataset")
            self.create_relationship(session, data_structure.org_publish_space,
                                   "PUBLISHED", "org_id", "space_id", "Organization", "Space")
            self.create_relationship(session, data_structure.org_own_collection,
                                   "OWNS", "org_id", "collection_slug", "Organization", "Collection")

        logging.info("Successfully created all relationships")

    def build_graph(self, data_structure: DataStructure, clear_first: bool = True):
        """
        Build complete graph from data structure.

        Args:
            data_structure (DataStructure): Complete data structure
            clear_first (bool): Whether to clear existing data first
        """
        try:
            #if clear_first:
                #self.clear_database()
            
            self.create_constraints_and_indexes()
            self.create_all_nodes(data_structure)
            self.create_all_relationships(data_structure)
            
            logging.info("Graph build completed successfully!")
            self.print_graph_stats()
            
        except Exception as e:
            logging.error(f"Error building graph: {e}")
            raise

    def print_graph_stats(self):
        """Print statistics about the graph."""
        with self.driver.session() as session:
            # Count nodes by type
            result = session.run("MATCH (n) RETURN labels(n)[0] as label, count(*) as count")
            print("\n=== Graph Statistics ===")
            print("Node counts by type:")
            for record in result:
                print(f"  {record['label']}: {record['count']}")
            
            # Count relationships by type
            result = session.run("MATCH ()-[r]->() RETURN type(r) as type, count(*) as count")
            print("\nRelationship counts by type:")
            for record in result:
                print(f"  {record['type']}: {record['count']}")
            
            # Total counts
            result = session.run("MATCH (n) RETURN count(*) as total")
            total_nodes = result.single()['total']
            result = session.run("MATCH ()-[r]->() RETURN count(*) as total")
            total_rels = result.single()['total']
            
            print(f"\nTotal nodes: {total_nodes}")
            print(f"Total relationships: {total_rels}\n")
