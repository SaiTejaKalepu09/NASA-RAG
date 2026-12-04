import json
import os
import gradio as gr
import spaces

from src.config.settings import settings
from src.embeddings.embedding_service import EmbeddingService
from src.generation.llm_service import get_llm_client
from src.generation.rag_pipeline import NasaRagPipeline
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.schemas import ProcessedDocument
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.vector_store.qdrant_store import QdrantVectorStore

# Initialize retriever once at Space startup
json_files = sorted(settings.processed_data_dir.glob("*.json"))
docs = [ProcessedDocument(**json.loads(p.read_text(encoding="utf-8"))) for p in json_files]
chunker = SectionAwareChunker(max_chunk_size=1200, chunk_overlap=150)
chunks = [c for doc in docs for c in chunker.chunk_document(doc)]

embedder = EmbeddingService(model_name="all-MiniLM-L6-v2")
store = QdrantVectorStore()
bm25 = BM25Retriever(chunks)
reranker = CrossEncoderReranker()
collection_name = store.build_collection_name(chunker.strategy_name, embedder.model_name)

retriever = HybridRetriever(
    collection_name=collection_name,
    embedder=embedder,
    vector_store=store,
    bm25_retriever=bm25,
    reranker=reranker,
)


@spaces.GPU(duration=30)
def ask_nasa_rag(question: str, retrieval_mode: str, top_k: int) -> tuple[str, str]:
    if not question.strip():
        return "Please enter a research question.", ""
    if not os.environ.get("GEMINI_API_KEY"):
        return "GEMINI_API_KEY is missing. Add it in Space Settings -> Variables and secrets.", ""

    llm_client = get_llm_client(provider="gemini")
    pipeline = NasaRagPipeline(retriever=retriever, llm_client=llm_client)
    result = pipeline.ask(
        question=question.strip(),
        retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        top_k=int(top_k),
    )

    answer_md = (
        f"{result.llm_response.answer}\n\n"
        f"---\n"
        f"*Model: `{result.llm_response.provider}/{result.llm_response.model}` · "
        f"Mode: `{result.retrieval_mode}` · Latency: `{result.llm_response.latency_seconds}s`*"
    )

    sources_lines = [f"### Cited NASA NTRS Sources ({len(result.sources)})"]
    for src in result.sources:
        pages = (
            f"p. {src.page_start}"
            if src.page_start == src.page_end
            else f"pp. {src.page_start}-{src.page_end}"
        )
        sources_lines.append(
            f"**[Source {src.source_number}] {src.title}** — NTRS `{src.document_id}` "
            f"({pages} · Sec: *{src.section_title}* · Score: `{src.relevance_score}`)\n"
            f"- Record URL: {src.source_url}\n"
            f"- Excerpt: _{src.excerpt}..._\n"
        )

    return answer_md, "\n".join(sources_lines)


with gr.Blocks(title="NASA Research Intelligence") as demo:
    gr.Markdown(
        f"# 🚀 NASA Research Intelligence\n"
        f"Evidence-grounded technical research assistant over **{len(docs)} NASA NTRS Mars reports "
        f"({len(chunks):,} chunks)** using Hybrid Retrieval (Qdrant + BM25 + RRF + Cross-Encoder)."
    )

    with gr.Row():
        with gr.Column(scale=3):
            question_box = gr.Textbox(
                label="Research Question",
                placeholder="Ask a technical question grounded in NASA Mars research reports...",
                lines=3,
            )
        with gr.Column(scale=1):
            mode_dropdown = gr.Dropdown(
                choices=["hybrid", "hybrid_rerank", "dense", "bm25"],
                value="hybrid",
                label="Retrieval Strategy",
            )
            topk_slider = gr.Slider(minimum=2, maximum=8, value=5, step=1, label="Top-K Passages")
            submit_btn = gr.Button("🔍 Search & Synthesize", variant="primary")

    gr.Examples(
        examples=[
            ["What are the main challenges and crew health risks of human exploration on Mars?", "hybrid", 5],
            ["What drilling depth categories were discussed at the Science Objectives for Human Exploration of Mars Workshop?", "hybrid_rerank", 5],
            ["How much solar power is available at Mars compared to Earth according to the AM IV workshop report?", "hybrid", 5],
        ],
        inputs=[question_box, mode_dropdown, topk_slider],
    )

    answer_output = gr.Markdown(label="Grounded Answer")
    sources_output = gr.Markdown(label="Cited Sources")

    submit_btn.click(
        fn=ask_nasa_rag,
        inputs=[question_box, mode_dropdown, topk_slider],
        outputs=[answer_output, sources_output],
    )

if __name__ == "__main__":
    demo.launch()