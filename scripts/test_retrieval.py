import json
from src.config.logger import get_logger
from src.config.settings import settings
from src.embeddings.embedding_service import EmbeddingService
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.schemas import ProcessedDocument
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger("test_retrieval")


def main() -> None:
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

        query = "What are the main challenges of human exploration on Mars?"
        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            logger.info("=" * 65)
            logger.info(f"MODE: {mode.upper()} | Query: '{query}'")
            hits = retriever.retrieve(query, mode=mode, top_k=3)  # type: ignore[arg-type]
            for rank, h in enumerate(hits, 1):
                score_val = h.get("rerank_score") or h.get("rrf_score") or h.get("score")
                preview = h["text"][:140].replace("\n", " ")
                logger.info(
                    f"  #{rank} [score={score_val}] doc={h['document_id']} "
                    f"(pp. {h['page_start']}-{h['page_end']}, sec='{h['section_title']}'): {preview}..."
                )
    finally:
        store.close()


if __name__ == "__main__":
    main()