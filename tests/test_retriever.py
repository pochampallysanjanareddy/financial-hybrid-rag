"""Unit tests for Hybrid Retriever (FAISS + BM25) and Reciprocal Rank Fusion."""
import pytest
from src.ingestion import DocumentChunk
from src.retriever import HybridRetriever, DenseEmbedder

@pytest.fixture
def sample_chunks():
    docs = [
        "iPhone net sales were $201.18 billion in fiscal 2024 compared to $200.58 billion in fiscal 2023.",
        "Services revenue reached an all-time record of $96.17 billion in fiscal 2024, representing 12.9% growth.",
        "Research and development expense was $31.37 billion, driven by artificial intelligence investments.",
        "Total cash and cash equivalents were $156.65 billion as of September 30, 2024."
    ]
    return [DocumentChunk(content=text, metadata={"source": "sample_10k.txt", "chunk_id": i}) for i, text in enumerate(docs)]

def test_sparse_bm25_retrieval(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks)
    sparse_results = retriever.retrieve_sparse("Services revenue growth 12.9%", top_k=2)
    
    assert len(sparse_results) > 0
    top_doc_idx = sparse_results[0][0]
    assert top_doc_idx == 1  # Should match chunk #1 (Services revenue)

def test_dense_faiss_retrieval(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks)
    dense_results = retriever.retrieve_dense("AI and machine learning R&D spending", top_k=2)
    
    assert len(dense_results) > 0
    assert len(dense_results) <= 2

def test_hybrid_rrf_fusion(sample_chunks):
    retriever = HybridRetriever(chunks=sample_chunks, alpha=0.6)
    hybrid_results = retriever.retrieve_hybrid("iPhone net sales and revenue", top_k=2)
    
    assert len(hybrid_results) > 0
    assert "chunk" in hybrid_results[0]
    assert "fusion_score" in hybrid_results[0]
    retrieved_chunk_ids = [res["chunk"].metadata["chunk_id"] for res in hybrid_results]
    assert 0 in retrieved_chunk_ids

