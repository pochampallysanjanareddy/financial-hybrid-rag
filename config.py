"""Configuration settings for Financial Hybrid RAG Pipeline."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

@dataclass
class RAGConfig:
    """Central configuration for RAG ingestion, retrieval, reranking, and generation."""
    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 600))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 100))
    
    # Embedding Model
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Reranker Model
    reranker_model_name: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    use_cohere_rerank: bool = bool(os.getenv("COHERE_API_KEY"))
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    
    # Hybrid Retrieval Parameters
    dense_top_k: int = int(os.getenv("DENSE_TOP_K", 10))
    sparse_top_k: int = int(os.getenv("SPARSE_TOP_K", 10))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", 4))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", 0.6))  # Weight for dense vs sparse
    
    # LLM Settings
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    default_llm_provider: str = os.getenv("DEFAULT_LLM_PROVIDER", "mock")  # 'openai', 'groq', 'local', or 'mock'
    
    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data"
    sample_data_dir: Path = project_root / "data" / "sample_reports"
    index_cache_dir: Path = project_root / "data" / "cache"

    def __post_init__(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sample_data_dir.mkdir(parents=True, exist_ok=True)
        self.index_cache_dir.mkdir(parents=True, exist_ok=True)
