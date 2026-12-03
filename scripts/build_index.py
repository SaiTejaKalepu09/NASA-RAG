import argparse
import json
import time
from src.config.logger import get_logger
from src.config.settings import settings
from src.embeddings.embedding_service import EmbeddingService
from src.processing.chunkers.base import BaseChunker
from src.processing.chunkers.recursive_chunker import RecursiveChunker
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.chunkers.sentence_chunker import SentenceWindowChunker
from src.processing.schemas import ProcessedDocument
from src.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger("build_index")


def get_chunker(name: str) -> BaseChunker:
    registry: dict[str, BaseChunker] = {
        "recursive": RecursiveChunker(chunk_size=1200, chunk_overlap=200),
        "section": SectionAwareChunker(max_chunk_size=1200, chunk_overlap=150),
        "sentence": SentenceWindowChunker(target_chars=1200, overlap_sentences=2),
    }
    if name not in registry:
        raise ValueError(f"Unknown chunker '{name}'. Choose from: {list(registry.keys())}")
    return registry[name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed, and index NASA papers into Qdrant.")
    parser.add_argument(
        "--chunker",
        type=str,
        default="section",
        choices=["recursive", "section", "sentence"],
    )
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    json_files = sorted(settings.processed_data_dir.glob("*.json"))
    docs = [
        ProcessedDocument(**json.loads(p.read_text(encoding="utf-8")))
        for p in json_files
    ]

    chunker = get_chunker(args.chunker)
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunker.chunk_document(doc))
    logger.info(f"Generated {len(all_chunks):,} chunks using '{chunker.strategy_name}'")

    embedder = EmbeddingService(model_name=args.model)
    vectors = embedder.embed_documents([c.text for c in all_chunks])

    store = QdrantVectorStore()
    try:
        collection_name = store.build_collection_name(chunker.strategy_name, args.model)
        store.recreate_collection(collection_name, vector_size=embedder.vector_size)
        store.upsert_chunks(collection_name, all_chunks, vectors)

        test_query = "What are the main challenges of human exploration on Mars?"
        q_vec = embedder.embed_query(test_query)
        hits = store.search(collection_name, q_vec, top_k=3)

        logger.info("=" * 65)
        logger.info(f"Indexed '{collection_name}' in {time.perf_counter() - t0:.1f}s")
        logger.info(f"Sanity Query: '{test_query}'")
        for rank, h in enumerate(hits, 1):
            logger.info(
                f"  #{rank} [score={h['score']}] doc={h['document_id']} "
                f"(pp. {h['page_start']}-{h['page_end']}, sec='{h['section_title']}'): "
                f"{h['text'][:140].replace(chr(10), ' ')}..."
            )
    finally:
        store.close()


if __name__ == "__main__":
    main()