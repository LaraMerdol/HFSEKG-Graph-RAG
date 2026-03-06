from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import numpy as np
from dataclasses import dataclass
import json
from enum import Enum

from EmbeddingService import EmbeddingService
from Engine import GraphRAGEngine
from GraphRag import GraphRAGConfig, Neo4jConnection, SearchStrategy
from SemanticSearch import SemanticSearch

# Request/Response Models
class QueryRequest(BaseModel):
    query: str
    strategy: str = "hybrid"

class TaskRequest(BaseModel):
    task_description: str
    se_activity: Optional[str] = None

class ModelComparisonRequest(BaseModel):
    model_ids: List[str]

# Lifespan context manager for FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.rag_engine = GraphRAGEngine(config)
    print("GraphRAG Engine initialized")
    yield
    # Shutdown
    app.state.rag_engine.close()
    print("GraphRAG Engine closed")

# Initialize FastAPI app
app = FastAPI(
    title="GraphRAG for SE Model Selection",
    description="API for querying software engineering pre-trained models using GraphRAG",
    version="1.0.0",
    lifespan=lifespan
)

# Configuration
config = GraphRAGConfig(
    neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    neo4j_user=os.getenv("NEO4J_USERNAME", "neo4j"),
    neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
)

# API Endpoints
@app.post("/query", response_model=Dict[str, Any])
async def query_graph(request: QueryRequest):
    """Query the GraphRAG system for model recommendations"""
    try:
        strategy = SearchStrategy(request.strategy.lower())
        results = app.state.rag_engine.query(request.query, strategy)
        return results
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid strategy: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model/{model_id}", response_model=Dict[str, Any])
async def get_model(model_id: str):
    """Get detailed information about a specific model"""
    try:
        model_details = app.state.rag_engine.get_model_details(model_id)
        if "error" in model_details:
            raise HTTPException(status_code=404, detail=model_details["error"])
        return model_details
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend", response_model=Dict[str, Any])
async def recommend_models(request: TaskRequest):
    """Get model recommendations for a specific SE task"""
    try:
        recommendations = app.state.rag_engine.recommend_for_task(
            request.task_description, 
            request.se_activity
        )
        return recommendations
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare", response_model=Dict[str, Any])
async def compare_models(request: ModelComparisonRequest):
    """Compare multiple models"""
    try:
        if len(request.model_ids) < 2:
            raise HTTPException(status_code=400, detail="At least 2 model IDs required")
        
        comparison = app.state.rag_engine.compare_models(request.model_ids)
        return comparison
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test Neo4j connection
        app.state.rag_engine.neo4j.execute_query("RETURN 1 as test")
        return {"status": "healthy", "neo4j": "connected"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


# Add these new request models
class QuestionRequest(BaseModel):
    question: str
    use_llm: bool = True

class RecommendWithExplanationRequest(BaseModel):
    task_description: str
    se_activity: Optional[str] = None

# Add these new endpoints to your FastAPI app

@app.post("/ask", response_model=Dict[str, Any])
async def ask_question(request: QuestionRequest):
    """Ask a natural language question about models"""
    try:
        if not hasattr(app.state, 'enhanced_rag_engine'):
            # Initialize enhanced engine if not exists
            llm_config = LLMConfig(
                model_type=os.getenv("LLM_TYPE", "local"),
                model_name=os.getenv("LLM_MODEL", "microsoft/phi-2"),
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )
            app.state.enhanced_rag_engine = EnhancedGraphRAGEngine(config, llm_config)
        
        result = app.state.enhanced_rag_engine.ask_question(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend-with-explanation", response_model=Dict[str, Any])
async def recommend_with_explanation(request: RecommendWithExplanationRequest):
    """Get model recommendations with natural language explanations"""
    try:
        if not hasattr(app.state, 'enhanced_rag_engine'):
            llm_config = LLMConfig(
                model_type=os.getenv("LLM_TYPE", "local"),
                model_name=os.getenv("LLM_MODEL", "microsoft/phi-2")
            )
            app.state.enhanced_rag_engine = EnhancedGraphRAGEngine(config, llm_config)
        
        result = app.state.enhanced_rag_engine.recommend_with_explanation(
            request.task_description
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare-with-analysis", response_model=Dict[str, Any])
async def compare_models_with_analysis(request: ModelComparisonRequest):
    """Compare models with LLM-generated analysis"""
    try:
        if not hasattr(app.state, 'enhanced_rag_engine'):
            llm_config = LLMConfig(
                model_type=os.getenv("LLM_TYPE", "local"),
                model_name=os.getenv("LLM_MODEL", "microsoft/phi-2")
            )
            app.state.enhanced_rag_engine = EnhancedGraphRAGEngine(config, llm_config)
        
        result = app.state.enhanced_rag_engine.compare_models_with_llm(request.model_ids)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))