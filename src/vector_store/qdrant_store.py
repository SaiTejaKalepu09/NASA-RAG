import uuid
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from src.config.logger import get_logger
from src.config.settings import settings
from src.processing.chunk_schemas import DocumentChunk

logger = get_logger(__name__)


class QdrantVectorStore:
    """Local persistent Qdrant vector database manager for experimental RAG collections."""

    def __init__(self) -> None:
        self.client = QdrantClient(path=str(settings.qdrant_path))

    @staticmethod
    def build_collection_name(strategy_name: str, model_name: str) -> str:
        safe_model = model_name.replace("/", "_").replace("-", "_").lower()
        return f"{strategy_name}__{safe_model}"

    @staticmethod
    def _chunk_id_to_uuid(chunk_id: str) -> str:
        """Convert deterministic string chunk_id into a stable UUIDv5 for Qdrant."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def recreate_collection(self, collection_name: str, vector_size: int) -> None:
        if self.client.collection_exists(collection_name):
            logger.info(f"Deleting existing collection: {collection_name}")
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(
            f"Created Qdrant collection '{collection_name}' (dim={vector_size}, Cosine)"
        )

    def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        batch_size: int = 256,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Mismatch between chunks count and vectors count")

        points = [
            PointStruct(
                id=self._chunk_id_to_uuid(chunk.chunk_id),
                vector=vec,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "published_date": chunk.published_date,
                    "source_url": chunk.source_url,
                    "strategy_name": chunk.strategy_name,
                    "chunk_index": chunk.chunk_index,
                    "section_title": chunk.section_title,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=collection_name, points=batch)

        logger.info(f"Upserted {len(points):,} vectors into '{collection_name}'")

    def search(
        self,
        collection_name: str,
        query_vector: list[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query_filter = None
        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=top_k,
        )

        results: list[dict[str, Any]] = []
        for hit in response.points:
            payload = hit.payload or {}
            results.append(
                {
                    "score": round(float(hit.score), 4),
                    "chunk_id": payload.get("chunk_id"),
                    "document_id": payload.get("document_id"),
                    "title": payload.get("title"),
                    "section_title": payload.get("section_title"),
                    "page_start": payload.get("page_start"),
                    "page_end": payload.get("page_end"),
                    "source_url": payload.get("source_url"),
                    "text": payload.get("text"),
                }
            )
        return results

    def close(self) -> None:
        self.client.close()