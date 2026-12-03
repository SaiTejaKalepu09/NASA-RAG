from src.processing.chunk_schemas import DocumentChunk
from src.processing.chunkers.base import BaseChunker
from src.processing.schemas import ProcessedDocument


class RecursiveChunker(BaseChunker):
    """Splits text recursively along structural separators with character overlap."""

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        self.strategy_name = f"recursive_{chunk_size}_{chunk_overlap}"

    def chunk_document(self, doc: ProcessedDocument) -> list[DocumentChunk]:
        full_text, page_spans = self.build_page_index(doc)
        if not full_text.strip():
            return []

        raw_chunks = self._split_text(full_text, list(self.separators))
        chunks: list[DocumentChunk] = []
        search_cursor = 0

        for idx, text in enumerate(raw_chunks):
            clean = text.strip()
            if not clean:
                continue

            pos = full_text.find(clean[:80], max(0, search_cursor - self.chunk_overlap))
            if pos == -1:
                pos = search_cursor
            end_pos = pos + len(clean)
            search_cursor = pos + max(1, len(clean) - self.chunk_overlap)

            page_start, page_end = self.resolve_page_range(pos, end_pos, page_spans)

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.document_id}_{self.strategy_name}_{idx:04d}",
                    document_id=doc.document_id,
                    title=doc.title,
                    published_date=doc.published_date,
                    source_url=doc.source_url,
                    strategy_name=self.strategy_name,
                    chunk_index=idx,
                    section_title="General",
                    page_start=page_start,
                    page_end=page_end,
                    char_count=len(clean),
                    word_count=len(clean.split()),
                    text=clean,
                )
            )

        return chunks

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[0] if separators else ""
        next_seps = separators[1:] if len(separators) > 1 else []

        splits = text.split(sep) if sep else list(text)
        merged: list[str] = []
        current = ""

        for piece in splits:
            candidate = f"{current}{sep}{piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                if len(piece) > self.chunk_size and next_seps:
                    merged.extend(self._split_text(piece, next_seps))
                    current = ""
                else:
                    current = piece

        if current:
            merged.append(current)

        # Apply overlap between adjacent chunks
        if self.chunk_overlap <= 0 or len(merged) <= 1:
            return merged

        overlapped: list[str] = [merged[0]]
        for i in range(1, len(merged)):
            prev_tail = overlapped[-1][-self.chunk_overlap :]
            overlapped.append(f"{prev_tail} {merged[i]}".strip())

        return overlapped