"""Integration tests for End-to-End Financial RAG Pipeline and Evaluation."""
import pytest
from pathlib import Path
from src.config import RAGConfig
from src.rag_pipeline import FinancialRAGPipeline
from src.evaluate import RAGASEvaluator

@pytest.fixture
def rag_pipeline():
    config = RAGConfig()
    pipeline = FinancialRAGPipeline(config)
    sample_file = config.sample_data_dir / "apple_10k_sample.txt"
    assert sample_file.exists(), f"Sample report file missing: {sample_file}"
    pipeline.index_documents([str(sample_file)])
    return pipeline

def test_pipeline_query_accuracy(rag_pipeline):
    query = "What was the total net sales for fiscal 2024?"
    output = rag_pipeline.query(query, top_k_rerank=2)
    
    assert "answer" in output
    assert "sources" in output
    assert "metrics" in output
    assert len(output["sources"]) > 0
    assert output["metrics"]["total_time_ms"] > 0

def test_pipeline_evaluation_suite(rag_pipeline):
    evaluator = RAGASEvaluator(rag_pipeline)
    eval_file = rag_pipeline.config.data_dir / "eval_dataset.json"
    assert eval_file.exists()
    
    summary = evaluator.run_benchmark(eval_file)
    assert summary["total_eval_samples"] > 0
    assert summary["mean_context_recall"] > 0.0
    assert summary["mean_context_precision"] > 0.0
    assert summary["mean_faithfulness"] > 0.0
