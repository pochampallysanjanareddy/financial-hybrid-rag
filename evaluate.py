"""Quantitative Evaluation Suite implementing RAGAS-style Metrics."""
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from src.rag_pipeline import FinancialRAGPipeline

class RAGASEvaluator:
    """Computes precision, recall, faithfulness, and answer relevance for RAG benchmarks."""

    def __init__(self, pipeline: FinancialRAGPipeline):
        self.pipeline = pipeline

    def evaluate_sample(self, question: str, ground_truth: str, retrieved_contexts: List[str], generated_answer: str) -> Dict[str, float]:
        """Calculates granular evaluation metrics for a single QA instance."""
        gt_tokens = set(ground_truth.lower().split())
        ans_tokens = set(generated_answer.lower().split())
        
        # 1. Context Recall: Proportion of ground truth facts present across all retrieved chunks
        all_context_text = " ".join(retrieved_contexts).lower()
        context_tokens = set(all_context_text.split())
        matched_gt_in_context = gt_tokens.intersection(context_tokens)
        context_recall = len(matched_gt_in_context) / (len(gt_tokens) + 1e-6)

        # 2. Context Precision: Rank-weighted relevance of retrieved chunks
        precision_scores = []
        for rank, chunk in enumerate(retrieved_contexts, 1):
            chunk_tokens = set(chunk.lower().split())
            overlap = len(gt_tokens.intersection(chunk_tokens)) / (len(gt_tokens) + 1e-6)
            if overlap > 0.3:
                precision_scores.append(1.0 / rank)
        context_precision = sum(precision_scores) / (len(precision_scores) + 1e-6) if precision_scores else 0.0
        context_precision = min(1.0, context_precision)

        # 3. Faithfulness: Proportion of generated answer tokens supported by context (Anti-hallucination)
        supported_tokens = ans_tokens.intersection(context_tokens)
        faithfulness = len(supported_tokens) / (len(ans_tokens) + 1e-6)

        # 4. Answer Relevance: Token overlap between generated answer and ground truth
        overlap_ans_gt = len(ans_tokens.intersection(gt_tokens))
        answer_relevance = (2 * overlap_ans_gt) / (len(ans_tokens) + len(gt_tokens) + 1e-6)

        return {
            "context_recall": round(min(1.0, context_recall), 4),
            "context_precision": round(min(1.0, context_precision), 4),
            "faithfulness": round(min(1.0, faithfulness), 4),
            "answer_relevance": round(min(1.0, answer_relevance), 4),
        }

    def run_benchmark(self, eval_dataset_path: str | Path) -> Dict[str, Any]:
        """Runs the entire test suite and reports aggregated mean scores."""
        path = Path(eval_dataset_path)
        with open(path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        results = []
        for item in dataset:
            query = item["question"]
            ground_truth = item["ground_truth"]
            
            rag_output = self.pipeline.query(query)
            contexts = [s["content"] for s in rag_output["sources"]]
            answer = rag_output["answer"]

            metrics = self.evaluate_sample(query, ground_truth, contexts, answer)
            results.append({
                "question": query,
                "ground_truth": ground_truth,
                "answer": answer,
                "metrics": metrics,
                "latency_ms": rag_output["metrics"]["total_time_ms"]
            })

        # Calculate Averages
        avg_recall = sum(r["metrics"]["context_recall"] for r in results) / len(results)
        avg_precision = sum(r["metrics"]["context_precision"] for r in results) / len(results)
        avg_faithfulness = sum(r["metrics"]["faithfulness"] for r in results) / len(results)
        avg_relevance = sum(r["metrics"]["answer_relevance"] for r in results) / len(results)
        avg_latency = sum(r["latency_ms"] for r in results) / len(results)

        summary = {
            "total_eval_samples": len(results),
            "mean_context_recall": round(avg_recall, 4),
            "mean_context_precision": round(avg_precision, 4),
            "mean_faithfulness": round(avg_faithfulness, 4),
            "mean_answer_relevance": round(avg_relevance, 4),
            "mean_latency_ms": round(avg_latency, 2),
            "detailed_results": results
        }
        return summary
