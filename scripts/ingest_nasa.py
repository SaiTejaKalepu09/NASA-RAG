import argparse
from src.config.logger import get_logger
from src.config.settings import settings
from src.ingestion.downloader import NasaPdfDownloader

logger = get_logger("ingest_nasa")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NASA NTRS research papers.")
    parser.add_argument(
        "--query",
        type=str,
        default=settings.default_search_topic,
        help="Search query for NASA NTRS",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of valid PDFs to download",
    )
    args = parser.parse_args()

    logger.info(f"Starting ingestion | query='{args.query}' | target={args.count}")
    downloader = NasaPdfDownloader()
    try:
        docs = downloader.run_ingestion(query=args.query, target_count=args.count)
        logger.info(f"Ingestion complete. Total verified PDFs: {len(docs)}")
    finally:
        downloader.close()


if __name__ == "__main__":
    main()