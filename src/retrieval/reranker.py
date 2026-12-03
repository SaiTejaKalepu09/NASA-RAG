from typing import Any
from sentence_transformers import CrossEncoder
from src.config.logger import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Re-scores candidate passages jointly with the query using a Cross-Encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        logger.info(f"Loading Cross-Encoder reranker: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        pairs = [(query, cand["text"]) for cand in candidates]
        scores = self.model.predict(pairs)

        reranked: list[dict[str, Any]] = []
        for cand, score in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = round(float(score), 4)
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]