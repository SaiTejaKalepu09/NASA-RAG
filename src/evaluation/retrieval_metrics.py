import math
from typing import Any


def is_chunk_relevant(
    chunk: dict[str, Any],
    expected_doc_ids: list[str],
    expected_keywords: list[str],
) -> bool:
    """
    A retrieved chunk is relevant if it comes from an expected NASA document
    AND contains at least one expected domain keyword (if specified).
    """
    doc_id = str(chunk.get("document_id", ""))
    if doc_id not in expected_doc_ids:
        return False

    if not expected_keywords:
        return True

    text_lower = str(chunk.get("text", "")).lower()
    return any(kw.lower() in text_lower for kw in expected_keywords)


def compute_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    expected_doc_ids: list[str],
    expected_keywords: list[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute HitRate@K, Precision@K, MRR, and nDCG@K for a single query."""
    top_k = retrieved_chunks[:k]
    relevances = [
        1 if is_chunk_relevant(c, expected_doc_ids, expected_keywords) else 0
        for c in top_k
    ]

    hit_rate = 1.0 if any(relevances) else 0.0
    precision_at_k = sum(relevances) / k if k > 0 else 0.0

    mrr = 0.0
    for rank, rel in enumerate(relevances, start=1):
        if rel == 1:
            mrr = 1.0 / rank
            break

    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_relevances, start=1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "hit_rate": hit_rate,
        "precision": precision_at_k,
        "mrr": mrr,
        "ndcg": ndcg,
    }