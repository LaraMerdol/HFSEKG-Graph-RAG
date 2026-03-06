graph_scheme = {
  "relations": [
    {
      "source": "Model",
      "target": "Task",
      "label": "DEFINED_FOR"
    },
    {
      "source": "Model",
      "target": "Model",
      "label": "IS_FINETUNED_FROM"
    },
    {
      "source": "Model",
      "target": "Paper",
      "label": "CITES"
    },
    {
      "source": "Model",
      "target": "Model",
      "label": "IS_ADAPTER_OF"
    },
    {
      "source": "Model",
      "target": "SETask",
      "label": "SUITABLE_FOR"
    },
    {
      "source": "Model",
      "target": "Chunk",
      "label": "HAS_CHUNK"
    },
    {
      "source": "Model",
      "target": "Dataset",
      "label": "TRAINED_ON"
    },
    {
      "source": "Model",
      "target": "Model",
      "label": "IS_MERGE_OF"
    },
    {
      "source": "Model",
      "target": "Model",
      "label": "IS_QUANTIZED_FROM"
    },
    {
      "source": "Dataset",
      "target": "Task",
      "label": "DEFINED_FOR"
    },
    {
      "source": "Dataset",
      "target": "Paper",
      "label": "CITES"
    },
    {
      "source": "Space",
      "target": "Model",
      "label": "USES_MODEL"
    },
    {
      "source": "Space",
      "target": "Dataset",
      "label": "USES_DATASET"
    },
    {
      "source": "SETask",
      "target": "SEActivity",
      "label": "USED_FOR"
    }
  ],
  "entities": [
    {
      "label": "Task",
      "properties": [
        {"name": "id", "type": "STRING"},
        {"name": "label", "type": "STRING"}
      ]
    },
    {
      "label": "Model",
      "properties": [
        {"name": "description", "type": "STRING"},
        {"name": "downloads", "type": "INTEGER"},
        {"name": "id", "type": "STRING"},
        {"name": "license", "type": "STRING"},
        {"name": "likes", "type": "INTEGER"},
        {"name": "name", "type": "STRING"},
        {"name": "region", "type": "STRING"}
      ]
    },
    {
      "label": "Dataset",
      "properties": [
        {"name": "description", "type": "STRING"},
        {"name": "downloads", "type": "INTEGER"},
        {"name": "id", "type": "STRING"},
        {"name": "license", "type": "STRING"},
        {"name": "likes", "type": "INTEGER"},
        {"name": "name", "type": "STRING"},
        {"name": "size", "type": "STRING"}
      ]
    },
    {
      "label": "Space",
      "properties": [
        {"name": "id", "type": "STRING"},
        {"name": "likes", "type": "INTEGER"},
        {"name": "name", "type": "STRING"}
      ]
    },
    {
      "label": "Paper",
      "properties": [
        {"name": "id", "type": "STRING"},
        {"name": "publishedAt", "type": "STRING"},
        {"name": "summary", "type": "STRING"},
        {"name": "title", "type": "STRING"},
        {"name": "upvotes", "type": "INTEGER"}
      ]
    },
    {
      "label": "SETask",
      "properties": [
        {"name": "id", "type": "STRING"},
        {"name": "label", "type": "STRING"}
      ]
    },
    {
      "label": "SEActivity",
      "properties": [
        {"name": "id", "type": "STRING"},
        {"name": "label", "type": "STRING"}
      ]
    }
  ]
}