from abc import ABC, abstractmethod
from src.processing.chunk_schemas import DocumentChunk
from src.processing.schemas import ProcessedDocument


class BaseChunker(ABC):
    """Abstract base class for all experimental chunking strategies."""

    strategy_name: str = "base"

    @abstractmethod
    def chunk_document(self, doc: ProcessedDocument) -> list[DocumentChunk]:
        """Split a ProcessedDocument into structured DocumentChunks."""
        raise NotImplementedError

    @staticmethod
    def build_page_index(doc: ProcessedDocument) -> tuple[str, list[tuple[int, int, int]]]:
        """
        Concatenate all pages with double newlines and return:
        (full_text, [(start_char, end_char, page_number), ...])
        """
        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        cursor = 0

        for page in doc.pages:
            text = page.clean_text
            start = cursor
            end = start + len(text)
            spans.append((start, end, page.page_number))
            parts.append(text)
            cursor = end + 2  # +2 for "\n\n" separator

        return "\n\n".join(parts), spans

    @staticmethod
    def resolve_page_range(
        start_char: int,
        end_char: int,
        spans: list[tuple[int, int, int]],
    ) -> tuple[int, int]:
        """Map a character span [start_char, end_char] to (page_start, page_end)."""
        matched_pages = [
            page_num
            for p_start, p_end, page_num in spans
            if p_end >= start_char and p_start <= end_char
        ]
        if not matched_pages:
            return (1, 1)
        return (min(matched_pages), max(matched_pages))