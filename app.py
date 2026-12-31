"""Streamlit Web Application for Financial Knowledge Assistant."""
import streamlit as st
import time
from pathlib import Path
from src.config import RAGConfig
from src.rag_pipeline import FinancialRAGPipeline
from src.evaluate import RAGASEvaluator

st.set_page_config(
    page_title="Financial Knowledge Assistant | Hybrid RAG",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.0rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem; border-bottom: 2px solid #E2E8F0; padding-bottom: 8px; }
    .sub-title { font-size: 0.95rem; color: #475569; margin-bottom: 1.2rem; margin-top: 6px; }
    .metric-badge { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 10px; margin-bottom: 10px; }
    .source-box { background-color: #F8FAFC; border-left: 4px solid #2563EB; padding: 12px; border-radius: 4px; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_pipeline():
    config = RAGConfig()
    rag = FinancialRAGPipeline(config)
    sample_file = config.sample_data_dir / "apple_10k_sample.txt"
    if sample_file.exists():
        rag.index_documents([str(sample_file)])
    return rag, config

pipeline, config = get_pipeline()

# Sidebar Controls
with st.sidebar:
    st.header("RAG Configurations")
    
    alpha = st.slider(
        "Hybrid Search Alpha (Dense vs Sparse)",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="0.0 = Pure BM25 (Sparse), 1.0 = Pure Vector Search (Dense)"
    )
    pipeline.config.hybrid_alpha = alpha
    
    top_k = st.slider("Top-k Reranked Chunks", min_value=1, max_value=8, value=4)
    
    st.divider()
    st.subheader("Upload Financial Reports")
    uploaded_files = st.file_uploader("Upload SEC 10-K, 10-Q or Earnings PDFs", type=["pdf", "txt"], accept_multiple_files=True)
    
    if uploaded_files:
        temp_dir = config.data_dir / "uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        for file in uploaded_files:
            target_path = temp_dir / file.name
            with open(target_path, "wb") as f:
                f.write(file.getbuffer())
            saved_paths.append(str(target_path))
        
        if st.button("Index Uploaded Documents", type="primary"):
            with st.spinner("Chunking and building Hybrid FAISS+BM25 Index..."):
                num_chunks = pipeline.index_documents(saved_paths)
                st.success(f"Successfully indexed {num_chunks} chunks.")

st.markdown('<div class="main-title">Financial Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Enterprise Hybrid RAG (FAISS + BM25) with Cross-Encoder Precision Reranking & RAGAS Benchmark</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Financial Q&A", "Retrieved Chunks & Citations", "Benchmark Evaluation (RAGAS)"])

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with tab1:
    # Example Quick Prompts
    st.markdown("**Quick Financial Inquiries:**")
    col1, col2, col3 = st.columns(3)
    sample_queries = [
        "What was the total net sales and operating income in fiscal 2024?",
        "How much revenue did Services generate and what was its growth?",
        "What was the total R&D expense and why did it increase?"
    ]
    
    selected_sample = None
    if col1.button("Net Sales & Operating Income"):
        selected_sample = sample_queries[0]
    if col2.button("Services Revenue & Growth"):
        selected_sample = sample_queries[1]
    if col3.button("R&D Expense & Drivers"):
        selected_sample = sample_queries[2]

    user_input = st.chat_input("Ask a financial question about the 10-K / Earnings report...") or selected_sample

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving hybrid context and reranking..."):
                result = pipeline.query(user_input, top_k_rerank=top_k)
                st.session_state.last_result = result
                
                answer = result["answer"]
                metrics = result["metrics"]
                
                st.markdown(answer)
                
                # Metric pill
                st.caption(f"Retrieval: **{metrics['retrieval_ms']}ms** | Rerank: **{metrics['rerank_ms']}ms** | Total: **{metrics['total_time_ms']}ms** | Top Chunks: **{len(result['sources'])}**")
                
                st.session_state.messages.append({"role": "assistant", "content": answer})

with tab2:
    st.subheader("Verified Retrieved Context & Reranker Scores")
    if st.session_state.last_result and st.session_state.last_result.get("sources"):
        sources = st.session_state.last_result["sources"]
        for idx, src in enumerate(sources, 1):
            with st.expander(f"Chunk #{src['chunk_id']} | Source: {src['source']} (Rerank Score: {src['rerank_score']})", expanded=(idx==1)):
                st.markdown(f"**Content:**\n\n{src['content']}")
                st.caption(f"Cross-Encoder Score: `{src['rerank_score']}` | Fusion RRF Score: `{src['fusion_score']}`")
    else:
        st.info("Ask a question in the Q&A tab to inspect retrieved chunks and cross-encoder scores.")

with tab3:
    st.subheader("Quantitative Benchmark Evaluation (RAGAS Framework)")
    st.markdown("""
    Evaluate pipeline fidelity on our curated benchmark dataset across four core metrics:
    * **Context Recall:** Coverage of ground-truth financial entities.
    * **Context Precision:** Signal-to-noise ratio in top-ranked chunks.
    * **Faithfulness:** Contextual factual consistency (anti-hallucination metric).
    * **Answer Relevance:** Semantic alignment with user question.
    """)
    
    if st.button("Run RAGAS Benchmark Suite", type="primary"):
        with st.spinner("Executing benchmark across evaluation dataset..."):
            eval_file = config.data_dir / "eval_dataset.json"
            evaluator = RAGASEvaluator(pipeline)
            summary = evaluator.run_benchmark(eval_file)
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Context Recall", f"{summary['mean_context_recall']*100:.1f}%")
            m2.metric("Context Precision", f"{summary['mean_context_precision']*100:.1f}%")
            m3.metric("Faithfulness", f"{summary['mean_faithfulness']*100:.1f}%")
            m4.metric("Avg Latency", f"{summary['mean_latency_ms']:.1f}ms")
            
            st.divider()
            st.subheader("Detailed Evaluation Results")
            for item in summary["detailed_results"]:
                with st.expander(f"Q: {item['question']}"):
                    st.write(f"**Ground Truth:** {item['ground_truth']}")
                    st.write(f"**Generated Answer:** {item['answer']}")
                    st.json(item["metrics"])
