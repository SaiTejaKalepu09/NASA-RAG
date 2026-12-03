import re
from src.processing.chunk_schemas import DocumentChunk
from src.processing.chunkers.base import BaseChunker
from src.processing.schemas import ProcessedDocument


class SentenceWindowChunker(BaseChunker):
    """Groups whole sentences up to target_chars with sentence-level overlap and hard max cap."""

    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

    def __init__(
        self,
        target_chars: int = 1200,
        overlap_sentences: int = 2,
        min_chunk_chars: int = 120,
    ) -> None:
        self.target_chars = target_chars
        self.overlap_sentences = overlap_sentences
        self.min_chunk_chars = min_chunk_chars
        self.strategy_name = f"sentence_{target_chars}_ov{overlap_sentences}"

    def chunk_document(self, doc: ProcessedDocument) -> list[DocumentChunk]:
        full_text, page_spans = self.build_page_index(doc)
        if not full_text.strip():
            return []

        raw_sentences = [
            s.strip()
            for s in self._SENTENCE_SPLIT_RE.split(full_text)
            if s.strip()
        ]
        # Hard-cap any giant unpunctuated table/block to target_chars
        sentences: list[str] = []
        for s in raw_sentences:
            if len(s) <= self.target_chars:
                sentences.append(s)
            else:
                for start in range(0, len(s), self.target_chars):
                    sentences.append(s[start : start + self.target_chars].strip())

        chunks: list[DocumentChunk] = []
        i = 0
        chunk_idx = 0
        search_cursor = 0

        while i < len(sentences):
            window: list[str] = []
            char_len = 0
            start_i = i

            while i < len(sentences):
                sent = sentences[i]
                added_len = len(sent) + (1 if window else 0)
                if window and char_len + added_len > self.target_chars:
                    break
                window.append(sent)
                char_len += added_len
                i += 1

            chunk_text = " ".join(window).strip()
            if len(chunk_text) >= self.min_chunk_chars:
                pos = full_text.find(window[0][:60], search_cursor)
                if pos == -1:
                    pos = search_cursor
                end_pos = pos + len(chunk_text)
                search_cursor = pos

                page_start, page_end = self.resolve_page_range(pos, end_pos, page_spans)

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.document_id}_{self.strategy_name}_{chunk_idx:04d}",
                        document_id=doc.document_id,
                        title=doc.title,
                        published_date=doc.published_date,
                        source_url=doc.source_url,
                        strategy_name=self.strategy_name,
                        chunk_index=chunk_idx,
                        section_title="General",
                        page_start=page_start,
                        page_end=page_end,
                        char_count=len(chunk_text),
                        word_count=len(chunk_text.split()),
                        text=chunk_text,
                    )
                )
                chunk_idx += 1

            if i < len(sentences):
                step_back = min(self.overlap_sentences, len(window) - 1)
                i = max(start_i + 1, i - step_back)

        return chunks