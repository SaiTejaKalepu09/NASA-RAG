from typing import Any, Literal
from src.config.logger import get_logger
from src.embeddings.embedding_service import EmbeddingService
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.reranker import CrossEncoderReranker
from src.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger(__name__)

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class HybridRetriever:
    """
    Combines Dense Vector Search (Qdrant) + Sparse Lexical Search (BM25)
    via Reciprocal Rank Fusion (RRF), with optional Cross-Encoder Reranking.
    """

    def __init__(
        self,
        collection_name: str,
        embedder: EmbeddingService,
        vector_store: QdrantVectorStore,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.collection_name = collection_name
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_pool_size: int = 20,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if mode == "dense":
            q_vec = self.embedder.embed_query(query)
            return self.vector_store.search(
                self.collection_name, q_vec, top_k=top_k, document_id=document_id
            )

        if mode == "bm25":
            return self.bm25_retriever.search(
                query, top_k=top_k, document_id=document_id
            )

        # Fetch candidate pools from both Dense and BM25
        q_vec = self.embedder.embed_query(query)
        dense_hits = self.vector_store.search(
            self.collection_name,
            q_vec,
            top_k=candidate_pool_size,
            document_id=document_id,
        )
        bm25_hits = self.bm25_retriever.search(
            query,
            top_k=candidate_pool_size,
            document_id=document_id,
        )

        fused = self._reciprocal_rank_fusion(dense_hits, bm25_hits)

        if mode == "hybrid" or self.reranker is None:
            return fused[:top_k]

        # Rerank top fused candidates with Cross-Encoder
        rerank_pool = fused[: min(15, len(fused))]
        return self.reranker.rerank(query, rerank_pool, top_k=top_k)

    def _reciprocal_rank_fusion(
        self,
        dense_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rrf_scores: dict[str, float] = {}
        chunk_lookup: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(dense_hits, start=1):
            cid = item["chunk_id"]
            chunk_lookup[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item["chunk_id"]
            if cid not in chunk_lookup:
                chunk_lookup[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        fused_results: list[dict[str, Any]] = []
        for cid in sorted_ids:
            entry = dict(chunk_lookup[cid])
            entry["rrf_score"] = round(rrf_scores[cid], 6)
            fused_results.append(entry)

        return fused_results