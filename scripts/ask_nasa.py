import argparse
import json
from src.config.logger import get_logger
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

logger = get_logger("ask_nasa")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a grounded research question to NASA RAG.")
    parser.add_argument(
        "--question",
        type=str,
        default="What are the main challenges and crew health risks of human exploration on Mars?",
    )
    parser.add_argument("--provider", type=str, default="gemini", choices=["gemini", "ollama"])
    parser.add_argument("--model", type=str, default=None, help="Override default LLM model name")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    json_files = sorted(settings.processed_data_dir.glob("*.json"))
    docs = [ProcessedDocument(**json.loads(p.read_text(encoding="utf-8"))) for p in json_files]

    chunker = SectionAwareChunker(max_chunk_size=1200, chunk_overlap=150)
    chunks = [c for doc in docs for c in chunker.chunk_document(doc)]

    embedder = EmbeddingService(model_name="all-MiniLM-L6-v2")
    store = QdrantVectorStore()
    bm25 = BM25Retriever(chunks)
    reranker = CrossEncoderReranker()

    try:
        collection_name = store.build_collection_name(chunker.strategy_name, embedder.model_name)
        retriever = HybridRetriever(
            collection_name=collection_name,
            embedder=embedder,
            vector_store=store,
            bm25_retriever=bm25,
            reranker=reranker,
        )
        llm_client = get_llm_client(provider=args.provider, model_name=args.model)  # type: ignore[arg-type]
        pipeline = NasaRagPipeline(retriever=retriever, llm_client=llm_client)

        result = pipeline.ask(question=args.question, retrieval_mode="hybrid_rerank", top_k=args.top_k)

        print("\n" + "=" * 75)
        print(f"QUESTION : {result.question}")
        print(
            f"ENGINE   : {result.llm_response.provider} ({result.llm_response.model}) "
            f"| Latency: {result.llm_response.latency_seconds}s"
        )
        print("=" * 75)
        print("\nGROUNDED ANSWER:\n")
        print(result.llm_response.answer)
        print("\n" + "-" * 75)
        print("CITED NASA SOURCES:")
        for src in result.sources:
            pages = (
                f"p. {src.page_start}"
                if src.page_start == src.page_end
                else f"pp. {src.page_start}-{src.page_end}"
            )
            print(
                f"  [Source {src.source_number}] {src.title} "
                f"(NTRS: {src.document_id} | {pages} | Sec: {src.section_title} | Score: {src.relevance_score})"
            )
            print(f"             URL: {src.source_url}")
        print("=" * 75 + "\n")
    finally:
        store.close()


if __name__ == "__main__":
    main()