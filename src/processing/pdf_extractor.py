import json
from pathlib import Path
import fitz  # PyMuPDF
from src.config.logger import get_logger
from src.config.settings import settings
from src.ingestion.schemas import NasaDocumentMetadata
from src.processing.schemas import ExtractedPage, ProcessedDocument
from src.processing.text_cleaner import ScientificTextCleaner

logger = get_logger(__name__)


class NasaPdfExtractor:
    """Extracts, cleans, and audits text from downloaded NASA NTRS PDFs."""

    LOW_TEXT_THRESHOLD_CHARS_PER_PAGE = 150.0

    def __init__(self) -> None:
        self.cleaner = ScientificTextCleaner()

    def process_manifest(
        self,
        manifest_name: str = "mars_corpus_manifest.json",
    ) -> list[ProcessedDocument]:
        manifest_path = settings.metadata_dir / manifest_name
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw_records = json.load(f)

        documents = [NasaDocumentMetadata(**rec) for rec in raw_records]
        processed_docs: list[ProcessedDocument] = []

        for doc in documents:
            if not doc.local_pdf_path:
                continue
            pdf_path = settings.base_dir / doc.local_pdf_path
            if not pdf_path.exists():
                logger.warning(f"Missing PDF file: {pdf_path}")
                continue

            processed = self.extract_document(doc, pdf_path)
            self._save_processed_document(processed)
            processed_docs.append(processed)

        return processed_docs

    def extract_document(
        self,
        meta: NasaDocumentMetadata,
        pdf_path: Path,
    ) -> ProcessedDocument:
        pages: list[ExtractedPage] = []
        total_clean_chars = 0

        with fitz.open(pdf_path) as pdf:
            total_pages = len(pdf)
            for page_idx in range(total_pages):
                page = pdf[page_idx]
                # sort=True orders text blocks by vertical then horizontal reading flow
                raw_text = page.get_text("text", sort=True)
                clean_text = self.cleaner.clean(raw_text)
                char_count = len(clean_text)

                if char_count > 0:
                    pages.append(
                        ExtractedPage(
                            page_number=page_idx + 1,
                            raw_char_count=len(raw_text),
                            clean_text=clean_text,
                        )
                    )
                    total_clean_chars += char_count

        avg_chars = total_clean_chars / total_pages if total_pages > 0 else 0.0
        low_text_flag = avg_chars < self.LOW_TEXT_THRESHOLD_CHARS_PER_PAGE

        status = "WARN_LOW_TEXT" if low_text_flag else "OK"
        logger.info(
            f"[{status}] {meta.document_id} | pages={len(pages)}/{total_pages} | "
            f"chars={total_clean_chars:,} | avg={avg_chars:.0f}/page"
        )

        return ProcessedDocument(
            document_id=meta.document_id,
            title=meta.title,
            authors=meta.authors,
            abstract=meta.abstract,
            published_date=meta.published_date,
            source_url=meta.source_url,
            total_pages=total_pages,
            extracted_pages=len(pages),
            total_clean_chars=total_clean_chars,
            avg_chars_per_page=round(avg_chars, 2),
            is_low_text_warning=low_text_flag,
            pages=pages,
        )

    def _save_processed_document(self, doc: ProcessedDocument) -> None:
        out_path = settings.processed_data_dir / f"{doc.document_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc.model_dump(), f, indent=2, ensure_ascii=False)