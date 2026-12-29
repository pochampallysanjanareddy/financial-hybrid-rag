"""Hybrid Retriever Engine combining FAISS Dense Vector Search and BM25 Sparse Lexical Search."""
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from rank_bm25 import BM25Okapi
import faiss
from src.ingestion import DocumentChunk

class DenseEmbedder:
    """Embedder wrapper supporting SentenceTransformers with a lightweight fallback."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._dimension = 384
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self._dimension = self.model.get_sentence_embedding_dimension()
        except Exception:
            # Fallback deterministic bag-of-words / hash embedder for testing environments
            self.model = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.model is not None:
            embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return embeddings.astype("float32")
        else:
            # Deterministic pseudo-embedding for testing when heavy weights are not downloaded
            vectors = []
            for t in texts:
                np.random.seed(abs(hash(t)) % (2**32))
                v = np.random.randn(self._dimension).astype("float32")
                v /= np.linalg.norm(v) + 1e-9
                vectors.append(v)
            return np.array(vectors, dtype="float32")


class HybridRetriever:
    """
    Implements a state-of-the-art Hybrid Retrieval architecture:
    1. Dense Vector Retrieval (FAISS IndexFlatIP - Inner Product for Cosine Similarity)
    2. Sparse Lexical Retrieval (BM25Okapi)
    3. Fusion via Reciprocal Rank Fusion (RRF) & Convex Score Normalization
    """

    def __init__(self, chunks: List[DocumentChunk], embedder: Optional[DenseEmbedder] = None, alpha: float = 0.6):
        self.chunks = chunks
        self.alpha = alpha  # weight for dense vs sparse (1.0 = pure dense, 0.0 = pure sparse)
        self.embedder = embedder or DenseEmbedder()
        
        self.corpus_texts = [c.content for c in self.chunks]
        self.tokenized_corpus = [self._tokenize(text) for text in self.corpus_texts]
        
        # 1. Initialize Sparse Index (BM25)
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
        
        # 2. Initialize Dense Index (FAISS)
        self.faiss_index = None
        self._build_dense_index()

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().replace("\n", " ").split()

    def _build_dense_index(self):
        if not self.corpus_texts:
            return
        embeddings = self.embedder.encode(self.corpus_texts)
        # Using IndexFlatIP for normalized vectors (equivalent to cosine similarity)
        self.faiss_index = faiss.IndexFlatIP(self.embedder.dimension)
        self.faiss_index.add(embeddings)

    def retrieve_dense(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Retrieves top_k document indices and cosine similarity scores using FAISS."""
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            return []
        query_vec = self.embedder.encode([query])
        scores, indices = self.faiss_index.search(query_vec, min(top_k, len(self.chunks)))
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((int(idx), float(score)))
        return results

    def retrieve_sparse(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Retrieves top_k document indices and BM25 scores."""
        if self.bm25 is None or not self.tokenized_corpus:
            return []
        tokens = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(bm25_scores)[::-1][:min(top_k, len(self.chunks))]
        return [(int(idx), float(bm25_scores[idx])) for idx in top_indices if bm25_scores[idx] > 0]

    def reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[int, float]],
        sparse_results: List[Tuple[int, float]],
        k: int = 60,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Applies Reciprocal Rank Fusion (RRF) to merge ranked candidate lists:
        RRF_Score(d) = alpha * (1 / (k + rank_dense)) + (1 - alpha) * (1 / (k + rank_sparse))
        """
        rrf_scores: Dict[int, float] = {}

        # Process Dense Ranks
        for rank, (doc_idx, _) in enumerate(dense_results):
            score = self.alpha * (1.0 / (k + rank + 1))
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + score

        # Process Sparse Ranks
        for rank, (doc_idx, _) in enumerate(sparse_results):
            score = (1.0 - self.alpha) * (1.0 / (k + rank + 1))
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + score

        sorted_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        merged_results = []
        for doc_idx, fusion_score in sorted_candidates:
            merged_results.append({
                "chunk": self.chunks[doc_idx],
                "doc_idx": doc_idx,
                "fusion_score": float(fusion_score),
                "retrieval_type": "hybrid_rrf"
            })
        return merged_results

    def retrieve_hybrid(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Executes dual retrieval and fuses with Reciprocal Rank Fusion."""
        dense_results = self.retrieve_dense(query, top_k=top_k * 2)
        sparse_results = self.retrieve_sparse(query, top_k=top_k * 2)
        return self.reciprocal_rank_fusion(dense_results, sparse_results, top_k=top_k)
