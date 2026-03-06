"""
Data management module for HFRetrival.

Handles initialization of data structures for entities and relationships,
and provides utilities for saving data to JSON files.
"""

import json
import logging
import os


class DataStructure:
    """Manages all data structures for entities and relationships."""

    def __init__(self):
        """Initialize all empty data structures."""
        # Entity data
        self.processed_tasks = []
        self.processed_models = []
        self.processed_datasets = []
        self.processed_spaces = []
        self.processed_papers = []
        self.processed_collections = []
        self.processed_users = []
        self.processed_orgs = []

        # Relation data
        self.model_definedFor_task = []
        self.model_adapter_model = []
        self.model_finetune_model = []
        self.model_merge_model = []
        self.model_quantized_model = []
        self.model_trainedOrFineTunedOn_dataset = []
        self.model_cite_paper = []
        self.dataset_definedFor_task = []
        self.dataset_cite_paper = []
        self.space_use_model = []
        self.space_use_dataset = []
        self.collection_contain_model = []
        self.collection_contain_dataset = []
        self.collection_contain_space = []
        self.collection_contain_paper = []
        self.username_publish_model = []
        self.username_publish_dataset = []
        self.username_publish_space = []
        self.user_publish_model = []
        self.user_publish_dataset = []
        self.user_publish_space = []
        self.user_publish_paper = []
        self.user_own_collection = []
        self.user_like_model = []
        self.user_like_dataset = []
        self.user_like_space = []
        self.user_follow_user = []
        self.user_affiliatedWith_org = []
        self.user_follow_org = []
        self.org_publish_model = []
        self.org_publish_dataset = []
        self.org_publish_space = []
        self.org_own_collection = []

        # Extra data
        self.task_ids = set()
        self.model_ids = set()
        self.dataset_ids = set()
        self.space_ids = set()
        self.paper_ids = set()
        self.collection_slugs = set()
        self.user_ids = set()
        self.org_ids = set()

        self.arxiv_ids = set()
        self.username_ids = set()


class DataManager:
    """Manages saving data to JSON files."""

    def __init__(self, output_dir: str):
        """
        Initialize data manager.

        Args:
            output_dir (str): Directory for storing output files
        """
        self.output_dir = output_dir

    def save_data(self, filename: str, data):
        """
        Save data to a JSON file in the output directory.

        Args:
            filename (str): Name of the file without extension
            data: Data to be serialized to JSON
        """
        with open(os.path.join(self.output_dir, f'{filename}.json'), 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)

    def save_entity_data(self, data_structure: DataStructure):
        """
        Save all processed entity data to JSON files.

        Args:
            data_structure (DataStructure): Data structure containing entity data
        """
        logging.info("Saving entity data...")
        save_entities = [
            ('tasks', data_structure.processed_tasks),
            ('models', data_structure.processed_models),
            ('datasets', data_structure.processed_datasets),
            ('spaces', data_structure.processed_spaces),
            ('papers', data_structure.processed_papers),
            ('collections', data_structure.processed_collections),
            ('users', data_structure.processed_users),
            ('orgs', data_structure.processed_orgs)
        ]
        for entity_name, data in save_entities:
            self.save_data(entity_name, data)

    def save_relation_data(self, data_structure: DataStructure):
        """
        Save all relationship data to JSON files.

        Args:
            data_structure (DataStructure): Data structure containing relationship data
        """
        logging.info("Saving relation data...")
        save_relations = [
            ('model_definedFor_task', data_structure.model_definedFor_task),
            ('model_adapter_model', data_structure.model_adapter_model),
            ('model_finetune_model', data_structure.model_finetune_model),
            ('model_merge_model', data_structure.model_merge_model),
            ('model_quantized_model', data_structure.model_quantized_model),
            ('model_trainedOrFineTunedOn_dataset', data_structure.model_trainedOrFineTunedOn_dataset),
            ('model_cite_paper', data_structure.model_cite_paper),
            ('dataset_definedFor_task', data_structure.dataset_definedFor_task),
            ('dataset_cite_paper', data_structure.dataset_cite_paper),
            ('space_use_model', data_structure.space_use_model),
            ('space_use_dataset', data_structure.space_use_dataset),
            ('collection_contain_model', data_structure.collection_contain_model),
            ('collection_contain_dataset', data_structure.collection_contain_dataset),
            ('collection_contain_space', data_structure.collection_contain_space),
            ('collection_contain_paper', data_structure.collection_contain_paper),
            ('user_publish_model', data_structure.user_publish_model),
            ('user_publish_dataset', data_structure.user_publish_dataset),
            ('user_publish_space', data_structure.user_publish_space),
            ('user_publish_paper', data_structure.user_publish_paper),
            ('user_own_collection', data_structure.user_own_collection),
            ('user_like_model', data_structure.user_like_model),
            ('user_like_dataset', data_structure.user_like_dataset),
            ('user_like_space', data_structure.user_like_space),
            ('user_follow_user', data_structure.user_follow_user),
            ('user_affiliatedWith_org', data_structure.user_affiliatedWith_org),
            ('user_follow_org', data_structure.user_follow_org),
            ('org_publish_model', data_structure.org_publish_model),
            ('org_publish_dataset', data_structure.org_publish_dataset),
            ('org_publish_space', data_structure.org_publish_space),
            ('org_own_collection', data_structure.org_own_collection)
        ]
        for relation_name, data in save_relations:
            self.save_data(relation_name, data)

    def save_extra_data(self, data_structure: DataStructure):
        """
        Save additional tracking data and ID sets to JSON files.

        Args:
            data_structure (DataStructure): Data structure containing extra data
        """
        logging.info("Saving extra data...")
        save_extra_data = [
            ('task_ids', data_structure.task_ids),
            ('model_ids', data_structure.model_ids),
            ('dataset_ids', data_structure.dataset_ids),
            ('space_ids', data_structure.space_ids),
            ('paper_ids', data_structure.paper_ids),
            ('collection_slugs', data_structure.collection_slugs),
            ('user_ids', data_structure.user_ids),
            ('org_ids', data_structure.org_ids),
            ('arxiv_ids', data_structure.arxiv_ids),
            ('username_ids', data_structure.username_ids),
            ('username_publish_model', data_structure.username_publish_model),
            ('username_publish_dataset', data_structure.username_publish_dataset),
            ('username_publish_space', data_structure.username_publish_space)
        ]

        os.makedirs(os.path.join(self.output_dir, 'extra_data'), exist_ok=True)

        for extra_data_name, data in save_extra_data:
            with open(os.path.join(self.output_dir, 'extra_data', f'{extra_data_name}.json'), 'w') as f:
                json.dump(data, f, indent=4)

    def save_all_data(self, data_structure: DataStructure):
        """
        Save all collected data to JSON files.

        Args:
            data_structure (DataStructure): Data structure containing all data
        """
        logging.info("Saving all data...")
        self.save_entity_data(data_structure)
        self.save_relation_data(data_structure)
        self.save_extra_data(data_structure)
