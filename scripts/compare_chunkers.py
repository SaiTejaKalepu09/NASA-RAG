import json
import statistics
from src.config.logger import get_logger
from src.config.settings import settings
from src.processing.chunkers.recursive_chunker import RecursiveChunker
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.chunkers.sentence_chunker import SentenceWindowChunker
from src.processing.schemas import ProcessedDocument

logger = get_logger("compare_chunkers")


def main() -> None:
    json_files = sorted(settings.processed_data_dir.glob("*.json"))
    docs = [
        ProcessedDocument(**json.loads(p.read_text(encoding="utf-8")))
        for p in json_files
    ]
    logger.info(f"Loaded {len(docs)} processed NASA documents for chunking experiment.")

    strategies = [
        RecursiveChunker(chunk_size=800, chunk_overlap=100),
        RecursiveChunker(chunk_size=1200, chunk_overlap=200),
        SectionAwareChunker(max_chunk_size=1200, chunk_overlap=150),
        SentenceWindowChunker(target_chars=1200, overlap_sentences=2),
    ]

    for chunker in strategies:
        all_chunks = []
        unique_sections = set()
        for doc in docs:
            doc_chunks = chunker.chunk_document(doc)
            all_chunks.extend(doc_chunks)
            for c in doc_chunks:
                unique_sections.add(c.section_title)

        lengths = [c.char_count for c in all_chunks]
        logger.info("-" * 65)
        logger.info(f"Strategy        : {chunker.strategy_name}")
        logger.info(f"Total Chunks    : {len(all_chunks):,}")
        logger.info(
            f"Char Length     : min={min(lengths)} | median={int(statistics.median(lengths))} | "
            f"mean={int(statistics.mean(lengths))} | max={max(lengths)}"
        )
        logger.info(f"Detected Sections: {len(unique_sections)}")

        # Print one sample chunk from the 2023 Mars Science Objectives report
        sample = next(
            (c for c in all_chunks if c.document_id == "20230001230" and c.chunk_index == 2),
            all_chunks[2],
        )
        logger.info(
            f"Sample [{sample.chunk_id}] (pages {sample.page_start}-{sample.page_end}, "
            f"section='{sample.section_title}'):\n{sample.text[:260]}...\n"
        )


if __name__ == "__main__":
    main()