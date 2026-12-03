from sentence_transformers import SentenceTransformer
from src.config.logger import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Unified wrapper around SentenceTransformer models for document & query embedding."""

    _QUERY_PREFIXES: dict[str, str] = {
        "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
        "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
        "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    }

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.vector_size: int = self.model.get_sentence_embedding_dimension()
        self.query_prefix: str = self._QUERY_PREFIXES.get(model_name, "")
        logger.info(f"Loaded {model_name} | embedding_dim={self.vector_size}")

    def embed_documents(
        self, texts: list[str], show_progress: bool = True
    ) -> list[list[float]]:
        """Encode a list of document chunks into L2-normalized dense vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query (applying model-specific query prefix if required)."""
        formatted_query = f"{self.query_prefix}{query}".strip()
        embedding = self.model.encode(
            formatted_query,
            normalize_embeddings=True,
        )
        return embedding.tolist()