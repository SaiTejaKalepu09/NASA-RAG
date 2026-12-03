import re
from src.processing.chunk_schemas import DocumentChunk
from src.processing.chunkers.base import BaseChunker
from src.processing.chunkers.recursive_chunker import RecursiveChunker
from src.processing.schemas import ProcessedDocument


class SectionAwareChunker(BaseChunker):
    """
    Detects NASA report section headings, preserves section_title metadata,
    and sub-splits oversized sections without crossing section boundaries.
    """

    # Matches lines like: "1. INTRODUCTION", "2.1 Mission Architecture", "ABSTRACT", "CONCLUSIONS"
    _HEADING_RE = re.compile(
        r"^(?:"
        r"(?:\d+(?:\.\d+){0,3}\.?\s+[A-Z][A-Za-z0-9\s\-:,/()]{2,80})"
        r"|(?:ABSTRACT|INTRODUCTION|BACKGROUND|METHODOLOGY|METHODS|RESULTS|DISCUSSION|CONCLUSIONS?|SUMMARY|REFERENCES|ACKNOWLEDGMENTS?)"
        r")$"
    )

    def __init__(self, max_chunk_size: int = 1200, chunk_overlap: int = 150) -> None:
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy_name = f"section_{max_chunk_size}_{chunk_overlap}"
        self._sub_splitter = RecursiveChunker(
            chunk_size=max_chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_document(self, doc: ProcessedDocument) -> list[DocumentChunk]:
        full_text, page_spans = self.build_page_index(doc)
        if not full_text.strip():
            return []

        sections = self._extract_sections(full_text)
        chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for sec_title, sec_text, sec_start in sections:
            sub_pieces = self._sub_splitter._split_text(
                sec_text, list(self._sub_splitter.separators)
            )
            local_cursor = 0
            for piece in sub_pieces:
                clean = piece.strip()
                if not clean:
                    continue

                rel_pos = sec_text.find(clean[:60], local_cursor)
                if rel_pos == -1:
                    rel_pos = local_cursor
                abs_start = sec_start + rel_pos
                abs_end = abs_start + len(clean)
                local_cursor = rel_pos + max(1, len(clean) - self.chunk_overlap)

                page_start, page_end = self.resolve_page_range(
                    abs_start, abs_end, page_spans
                )

                # Prepend section context to text so embeddings capture section semantics
                enriched_text = (
                    f"[{sec_title}]\n{clean}" if sec_title != "General" else clean
                )

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.document_id}_{self.strategy_name}_{chunk_idx:04d}",
                        document_id=doc.document_id,
                        title=doc.title,
                        published_date=doc.published_date,
                        source_url=doc.source_url,
                        strategy_name=self.strategy_name,
                        chunk_index=chunk_idx,
                        section_title=sec_title,
                        page_start=page_start,
                        page_end=page_end,
                        char_count=len(enriched_text),
                        word_count=len(enriched_text.split()),
                        text=enriched_text,
                    )
                )
                chunk_idx += 1

        return chunks

    def _extract_sections(self, full_text: str) -> list[tuple[str, str, int]]:
        """Return list of (section_title, section_body, start_char_offset)."""
        lines = full_text.splitlines(keepends=True)
        sections: list[tuple[str, str, int]] = []

        current_title = "Front Matter / Abstract"
        current_lines: list[str] = []
        current_start = 0
        cursor = 0

        for line in lines:
            stripped = line.strip()
            if (
                3 <= len(stripped) <= 90
                and not stripped.endswith(".")
                and self._HEADING_RE.match(stripped)
            ):
                body = "".join(current_lines).strip()
                if body:
                    sections.append((current_title, body, current_start))
                current_title = stripped
                current_lines = []
                current_start = cursor
            else:
                current_lines.append(line)
            cursor += len(line)

        trailing = "".join(current_lines).strip()
        if trailing:
            sections.append((current_title, trailing, current_start))

        return sections