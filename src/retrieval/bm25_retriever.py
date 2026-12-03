import re
from typing import Any
from rank_bm25 import BM25Okapi
from src.config.logger import get_logger
from src.processing.chunk_schemas import DocumentChunk

logger = get_logger(__name__)


class BM25Retriever:
    """In-memory lexical BM25 retriever over DocumentChunks for exact keyword matching."""

    _TOKEN_RE = re.compile(r"[a-zA-Z0-9\-]+")

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        tokenized_corpus = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"Built BM25 index over {len(chunks):,} chunks.")

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        return [tok.lower() for tok in cls._TOKEN_RE.findall(text)]

    def search(
        self,
        query: str,
        top_k: int = 20,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        scored_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx in scored_indices:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            if document_id and chunk.document_id != document_id:
                continue

            results.append(
                {
                    "score": round(float(scores[idx]), 4),
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "section_title": chunk.section_title,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "source_url": chunk.source_url,
                    "text": chunk.text,
                }
            )
            if len(results) >= top_k:
                break

        return results