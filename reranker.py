"""Cross-Encoder and Cohere Precision Reranker."""
from typing import List, Dict, Any, Optional
import os

class CrossEncoderReranker:
    """
    Precision Reranker that jointly scores Query and Document chunks:
    Score = CrossEncoder(Query, Document_Context)
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", cohere_api_key: Optional[str] = None):
        self.model_name = model_name
        self.cohere_api_key = cohere_api_key or os.getenv("COHERE_API_KEY")
        self.cross_encoder = None
        self._init_model()

    def _init_model(self):
        if not self.cohere_api_key:
            try:
                from sentence_transformers import CrossEncoder
                self.cross_encoder = CrossEncoder(self.model_name)
            except Exception:
                self.cross_encoder = None

    def rerank(self, query: str, candidate_chunks: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
        """Reranks candidate chunks based on true deep joint cross-attention."""
        if not candidate_chunks:
            return []

        # 1. Option: Cohere Rerank API
        if self.cohere_api_key:
            return self._rerank_cohere(query, candidate_chunks, top_k)

        # 2. Option: Local SentenceTransformers CrossEncoder
        if self.cross_encoder is not None:
            pairs = [(query, item["chunk"].content) for item in candidate_chunks]
            scores = self.cross_encoder.predict(pairs)
            
            scored_candidates = []
            for item, score in zip(candidate_chunks, scores):
                scored_candidates.append({
                    "chunk": item["chunk"],
                    "doc_idx": item.get("doc_idx"),
                    "fusion_score": item.get("fusion_score", 0.0),
                    "rerank_score": float(score),
                    "source": item["chunk"].metadata.get("source", "unknown"),
                    "chunk_id": item["chunk"].metadata.get("chunk_id", 0)
                })
            
            # Sort descending by cross-encoder score
            scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored_candidates[:top_k]

        # 3. Fallback: Hybrid score passthrough with lexical precision boost
        scored_candidates = []
        query_words = set(query.lower().split())
        for item in candidate_chunks:
            content_words = item["chunk"].content.lower().split()
            overlap = len(query_words.intersection(content_words)) / (len(query_words) + 1e-6)
            simulated_rerank = item.get("fusion_score", 0.0) * 10 + overlap
            scored_candidates.append({
                "chunk": item["chunk"],
                "doc_idx": item.get("doc_idx"),
                "fusion_score": item.get("fusion_score", 0.0),
                "rerank_score": float(simulated_rerank),
                "source": item["chunk"].metadata.get("source", "unknown"),
                "chunk_id": item["chunk"].metadata.get("chunk_id", 0)
            })
            
        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_candidates[:top_k]

    def _rerank_cohere(self, query: str, candidate_chunks: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        import cohere
        client = cohere.Client(self.cohere_api_key)
        docs = [item["chunk"].content for item in candidate_chunks]
        response = client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=docs,
            top_n=top_k
        )
        
        reranked = []
        for result in response.results:
            orig_item = candidate_chunks[result.index]
            reranked.append({
                "chunk": orig_item["chunk"],
                "doc_idx": orig_item.get("doc_idx"),
                "fusion_score": orig_item.get("fusion_score", 0.0),
                "rerank_score": float(result.relevance_score),
                "source": orig_item["chunk"].metadata.get("source", "unknown"),
                "chunk_id": orig_item["chunk"].metadata.get("chunk_id", 0)
            })
        return reranked
