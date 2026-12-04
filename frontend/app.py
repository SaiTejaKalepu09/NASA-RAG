import httpx
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="NASA Research Intelligence",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 NASA Research Intelligence")
st.caption("Evidence-Grounded Technical Research Assistant powered by Hybrid RAG (Qdrant + BM25 + Cross-Encoder)")

with st.sidebar:
    st.header("⚙️ RAG Pipeline Controls")
    provider = st.selectbox(
        "LLM Provider",
        options=["gemini", "ollama"],
        index=0,
        help="Switch between cloud Gemini and local Ollama inference",
    )
    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        options=["hybrid", "hybrid_rerank", "dense", "bm25"],
        index=0,
        help="hybrid (RRF) achieved 100% HitRate@5; hybrid_rerank achieved 0.889 MRR",
    )
    top_k = st.slider("Top-K Evidence Passages", min_value=2, max_value=8, value=5)

    st.divider()
    try:
        health = httpx.get(f"{API_BASE_URL}/health", timeout=3.0).json()
        st.success(
            f"API Online · {health['indexed_documents']} NASA Papers · "
            f"{health['indexed_chunks']:,} Chunks"
        )
    except Exception:
        st.error("FastAPI backend offline. Start it with: uvicorn src.api.main:app")

sample_questions = [
    "What are the main challenges and crew health risks of human exploration on Mars?",
    "What drilling depth categories were discussed at the Science Objectives for Human Exploration of Mars Workshop?",
    "How much solar power is available at Mars compared to Earth?",
    "What role does in-situ resource utilization (ISRU) play in affordable Mars exploration?",
]

selected_sample = st.selectbox("💡 Try a sample Mars research question (or type your own below):", [""] + sample_questions)
question = st.text_area(
    "Research Question",
    value=selected_sample,
    height=90,
    placeholder="Ask a technical question grounded in NASA NTRS research reports...",
)

if st.button("🔍 Search & Synthesize Answer", type="primary", disabled=not question.strip()):
    with st.spinner(f"Retrieving NASA passages ({retrieval_mode}) and generating answer via {provider}..."):
        try:
            resp = httpx.post(
                f"{API_BASE_URL}/ask",
                json={
                    "question": question.strip(),
                    "provider": provider,
                    "retrieval_mode": retrieval_mode,
                    "top_k": top_k,
                },
                timeout=300.0,
            )
            resp.raise_for_status()
            data = resp.json()

            st.subheader("Synthesized Research Answer")
            st.markdown(data["llm_response"]["answer"])

            st.caption(
                f"Model: `{data['llm_response']['provider']}/{data['llm_response']['model']}` · "
                f"Retrieval: `{data['retrieval_mode']}` · "
                f"Generation Latency: `{data['llm_response']['latency_seconds']}s`"
            )

            st.divider()
            st.subheader(f"📚 Cited NASA NTRS Sources ({len(data['sources'])})")
            for src in data["sources"]:
                pages = (
                    f"p. {src['page_start']}"
                    if src["page_start"] == src["page_end"]
                    else f"pp. {src['page_start']}-{src['page_end']}"
                )
                header = (
                    f"[Source {src['source_number']}] {src['title']} — "
                    f"NTRS `{src['document_id']}` ({pages} · Sec: {src['section_title']} · Score: {src['relevance_score']})"
                )
                with st.expander(header):
                    st.markdown(f"**Official NASA NTRS Record:** [{src['source_url']}]({src['source_url']})")
                    st.text(src["excerpt"])
        except httpx.HTTPStatusError as exc:
            st.error(f"API Error ({exc.response.status_code}): {exc.response.text}")
        except Exception as exc:
            st.error(f"Request failed: {exc}")