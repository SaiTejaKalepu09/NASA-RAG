import time
from typing import Any
import httpx
from src.config.logger import get_logger
from src.config.settings import settings
from src.ingestion.schemas import NasaDocumentMetadata

logger = get_logger(__name__)


class NasaNtrsClient:
    """Client for querying NASA Technical Reports Server (NTRS) OpenAPI."""

    def __init__(self) -> None:
        self.base_url = settings.nasa_ntrs_base_url.rstrip("/")
        self.client = httpx.Client(
            timeout=settings.request_timeout_seconds,
            headers={"User-Agent": "NASA-Research-Intelligence-RAG/0.1"},
            follow_redirects=True,
        )

    def search_papers(
        self,
        query: str,
        target_count: int = 20,
        page_size: int = 25,
    ) -> list[NasaDocumentMetadata]:
        """
        Search NTRS and collect up to `target_count` records that have
        publicly downloadable full-text PDFs.
        """
        collected: list[NasaDocumentMetadata] = []
        page_from = 0

        while len(collected) < target_count:
            payload = {
                "q": query,
                "page": {"size": page_size, "from": page_from},
            }
            logger.info(f"Querying NTRS | query='{query}' | offset={page_from}")

            response = self._post_with_retry("/citations/search", payload)
            results = response.get("results", [])

            if not results:
                logger.warning("No more results returned from NTRS.")
                break

            for item in results:
                parsed = self._parse_citation(item)
                if parsed:
                    collected.append(parsed)
                    if len(collected) >= target_count:
                        break

            page_from += page_size
            time.sleep(0.5)  # Polite pacing against NASA servers

        logger.info(f"Collected {len(collected)} downloadable PDF metadata records.")
        return collected

    def _post_with_retry(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        for attempt in range(1, settings.max_retries + 1):
            try:
                resp = self.client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as exc:
                logger.warning(f"Attempt {attempt}/{settings.max_retries} failed: {exc}")
                if attempt == settings.max_retries:
                    raise
                time.sleep(2 ** attempt)
        return {}

    def _parse_citation(self, item: dict[str, Any]) -> NasaDocumentMetadata | None:
        """Extract metadata only if a public full-text PDF download link exists."""
        doc_id = str(item.get("id", "")).strip()
        title = str(item.get("title", "")).strip()
        if not doc_id or not title:
            return None

        pdf_url = self._extract_pdf_url(item)
        if not pdf_url:
            return None

        authors = [
            aff.get("meta", {}).get("author", {}).get("name", "")
            for aff in item.get("authorAffiliations", [])
            if aff.get("meta", {}).get("author", {}).get("name")
        ]

        pub_date = None
        publications = item.get("publications", [])
        if publications and isinstance(publications, list):
            pub_date = publications[0].get("publicationDate")

        return NasaDocumentMetadata(
            document_id=doc_id,
            title=title,
            authors=authors,
            abstract=str(item.get("abstract", "")).strip(),
            published_date=pub_date,
            document_type=item.get("stiType"),
            subject_categories=item.get("subjectCategories", []),
            keywords=item.get("keywords", []),
            source_url=f"https://ntrs.nasa.gov/citations/{doc_id}",
            pdf_url=pdf_url,
        )

    def _extract_pdf_url(self, item: dict[str, Any]) -> str | None:
        """Find the first full-text PDF link in the NTRS downloads array."""
        for dl in item.get("downloads", []):
            links = dl.get("links", {})
            pdf_path = links.get("pdf") or links.get("original")
            mimetype = str(dl.get("mimetype", "")).lower()
            if pdf_path and ("pdf" in mimetype or pdf_path.lower().endswith(".pdf")):
                if pdf_path.startswith("http"):
                    return pdf_path
                return f"https://ntrs.nasa.gov{pdf_path}"
        return None

    def close(self) -> None:
        self.client.close()