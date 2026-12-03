import json
import statistics
from src.config.logger import get_logger
from src.config.settings import settings
from src.embeddings.embedding_service import EmbeddingService
from src.evaluation.retrieval_metrics import compute_retrieval_metrics
from src.generation.llm_service import get_llm_client
from src.generation.rag_pipeline import NasaRagPipeline
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.schemas import ProcessedDocument
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger("evaluate_rag")


def main() -> None:
    eval_path = settings.evaluation_dir / "mars_eval_set.json"
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    answerable_items = [item for item in eval_items if item.get("answerable", True)]
    unanswerable_items = [item for item in eval_items if not item.get("answerable", True)]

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

        print("\n" + "=" * 78)
        print(f"RETRIEVAL BENCHMARK ({len(answerable_items)} Mars Questions | Top-5)")
        print("=" * 78)
        print(f"{'Mode':<16} | {'HitRate@5':>9} | {'Precision@5':>11} | {'MRR':>8} | {'nDCG@5':>8}")
        print("-" * 78)

        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            metrics_list = []
            for item in answerable_items:
                hits = retriever.retrieve(item["question"], mode=mode, top_k=5)  # type: ignore[arg-type]
                m = compute_retrieval_metrics(
                    hits,
                    expected_doc_ids=item["expected_doc_ids"],
                    expected_keywords=item["expected_keywords"],
                    k=5,
                )
                metrics_list.append(m)

            avg_hit = statistics.mean(m["hit_rate"] for m in metrics_list)
            avg_prec = statistics.mean(m["precision"] for m in metrics_list)
            avg_mrr = statistics.mean(m["mrr"] for m in metrics_list)
            avg_ndcg = statistics.mean(m["ndcg"] for m in metrics_list)

            print(
                f"{mode:<16} | {avg_hit:>8.1%} | {avg_prec:>10.1%} | {avg_mrr:>8.3f} | {avg_ndcg:>8.3f}"
            )

        print("=" * 78)

        # Hallucination / Abstention Test on Out-of-Scope Question
        if unanswerable_items and settings.gemini_api_key:
            llm_client = get_llm_client(provider="gemini")
            pipeline = NasaRagPipeline(retriever=retriever, llm_client=llm_client)
            oos = unanswerable_items[0]
            res = pipeline.ask(oos["question"], retrieval_mode="hybrid_rerank", top_k=3)
            print("\nHALLUCINATION / ABSTENTION TEST:")
            print(f"Q: {oos['question']}")
            print(f"A: {res.llm_response.answer}\n")
    finally:
        store.close()


if __name__ == "__main__":
    main()