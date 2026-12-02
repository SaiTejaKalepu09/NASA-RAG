import json
import time
from pathlib import Path
import httpx
from src.config.logger import get_logger
from src.config.settings import settings
from src.ingestion.nasa_client import NasaNtrsClient
from src.ingestion.schemas import NasaDocumentMetadata

logger = get_logger(__name__)


class NasaPdfDownloader:
    """Downloads NASA NTRS PDFs with validation, retries, and manifest checkpointing."""

    def __init__(self, manifest_name: str = "mars_corpus_manifest.json") -> None:
        self.manifest_path: Path = settings.metadata_dir / manifest_name
        self.client = httpx.Client(
            timeout=settings.request_timeout_seconds * 2,
            headers={"User-Agent": "NASA-Research-Intelligence-RAG/0.1"},
            follow_redirects=True,
        )

    def run_ingestion(
        self,
        query: str = settings.default_search_topic,
        target_count: int = 20,
    ) -> list[NasaDocumentMetadata]:
        """Search NTRS, download PDFs, and save the verified corpus manifest."""
        ntrs_client = NasaNtrsClient()
        try:
            # Fetch a slight buffer (target_count + 5) in case a few PDF links fail
            candidates = ntrs_client.search_papers(
                query=query,
                target_count=target_count + 5,
            )
        finally:
            ntrs_client.close()

        verified_docs: list[NasaDocumentMetadata] = []

        for doc in candidates:
            if len(verified_docs) >= target_count:
                break

            dest_path = settings.raw_data_dir / f"{doc.document_id}.pdf"

            if self._is_valid_pdf(dest_path):
                logger.info(f"[SKIP] Already downloaded: {dest_path.name}")
                doc.local_pdf_path = str(dest_path.relative_to(settings.base_dir))
                verified_docs.append(doc)
                continue

            success = self._download_file(doc.pdf_url, dest_path)
            if success and self._is_valid_pdf(dest_path):
                doc.local_pdf_path = str(dest_path.relative_to(settings.base_dir))
                verified_docs.append(doc)
                logger.info(
                    f"[OK] ({len(verified_docs)}/{target_count}) Saved {dest_path.name} "
                    f"({dest_path.stat().st_size / 1024:.1f} KB)"
                )
                time.sleep(0.5)
            else:
                logger.warning(f"[FAIL] Invalid or failed PDF for {doc.document_id}")
                if dest_path.exists():
                    dest_path.unlink()

        self._save_manifest(verified_docs)
        return verified_docs

    def _download_file(self, url: str, dest_path: Path) -> bool:
        for attempt in range(1, settings.max_retries + 1):
            try:
                with self.client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with open(dest_path, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=8192):
                            f.write(chunk)
                return True
            except httpx.HTTPError as exc:
                logger.warning(
                    f"Download attempt {attempt}/{settings.max_retries} failed for {url}: {exc}"
                )
                if attempt < settings.max_retries:
                    time.sleep(2 ** attempt)
        return False

    @staticmethod
    def _is_valid_pdf(path: Path) -> bool:
        """Verify file exists, is non-empty, and starts with %PDF magic bytes."""
        if not path.exists() or path.stat().st_size < 1024:
            return False
        with open(path, "rb") as f:
            header = f.read(5)
        return header == b"%PDF-"

    def _save_manifest(self, docs: list[NasaDocumentMetadata]) -> None:
        data = [doc.model_dump() for doc in docs]
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Manifest saved with {len(docs)} documents -> {self.manifest_path}")

    def close(self) -> None:
        self.client.close()