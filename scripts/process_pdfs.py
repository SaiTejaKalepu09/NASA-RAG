from src.config.logger import get_logger
from src.processing.pdf_extractor import NasaPdfExtractor

logger = get_logger("process_pdfs")


def main() -> None:
    extractor = NasaPdfExtractor()
    docs = extractor.process_manifest()

    low_text_docs = [d for d in docs if d.is_low_text_warning]
    total_pages = sum(d.total_pages for d in docs)
    total_chars = sum(d.total_clean_chars for d in docs)

    logger.info("=" * 60)
    logger.info(f"PDF Processing Audit Complete | Documents: {len(docs)}")
    logger.info(f"Total Pages: {total_pages} | Total Clean Characters: {total_chars:,}")
    logger.info(f"Low-Text / Possible Scanned PDFs: {len(low_text_docs)}")
    for d in low_text_docs:
        logger.warning(
            f"  -> {d.document_id}: '{d.title[:55]}' (avg {d.avg_chars_per_page} chars/page)"
        )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()