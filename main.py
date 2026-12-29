"""FastAPI Backend Server for Financial Hybrid RAG."""
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import shutil
from pathlib import Path

from src.config import RAGConfig
from src.rag_pipeline import FinancialRAGPipeline
from src.evaluate import RAGASEvaluator

app = FastAPI(
    title="Financial Knowledge Assistant API",
    description="Hybrid RAG (FAISS + BM25) with Cross-Encoder Reranking & Financial Grounding",
    version="1.0.0"
)

config = RAGConfig()
pipeline = FinancialRAGPipeline(config)

# Pre-index sample data on startup if available
sample_file = config.sample_data_dir / "apple_10k_sample.txt"
if sample_file.exists():
    pipeline.index_documents([str(sample_file)])

class QueryRequest(BaseModel):
    query: str = Field(..., example="What was the total Services revenue in fiscal 2024?")
    top_k_rerank: Optional[int] = Field(4, example=4)

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[Dict[str, Any]]
    metrics: Dict[str, float]

class EvaluationResponse(BaseModel):
    total_eval_samples: int
    mean_context_recall: float
    mean_context_precision: float
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_latency_ms: float

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "indexed_chunks": len(pipeline.chunks),
        "embedding_model": config.embedding_model_name,
        "reranker_model": config.reranker_model_name
    }

@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """Executes Hybrid Retrieval (FAISS + BM25), Cross-Encoder Reranking, and Answer Synthesis."""
    try:
        result = pipeline.query(request.query, top_k_rerank=request.top_k_rerank)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Uploads a PDF or TXT file and dynamically updates the hybrid index."""
    upload_dir = config.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / file.filename
    
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    num_chunks = pipeline.index_documents([str(save_path)])
    return {
        "filename": file.filename,
        "status": "successfully_indexed",
        "total_chunks_indexed": num_chunks
    }

@app.get("/evaluate", response_model=EvaluationResponse)
def run_evaluation():
    """Runs the benchmark evaluation suite across the test dataset."""
    eval_file = config.data_dir / "eval_dataset.json"
    if not eval_file.exists():
        raise HTTPException(status_code=404, detail="Evaluation dataset not found.")
    
    evaluator = RAGASEvaluator(pipeline)
    summary = evaluator.run_benchmark(eval_file)
    return summary

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.project_root.name, port=8000)
