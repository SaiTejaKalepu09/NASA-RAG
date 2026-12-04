import json
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.config.logger import get_logger
from src.config.settings import settings
from src.embeddings.embedding_service import EmbeddingService
from src.generation.llm_service import ProviderName, get_llm_client
from src.generation.rag_pipeline import NasaRagPipeline, RagAnswerResult
from src.processing.chunkers.section_chunker import SectionAwareChunker
from src.processing.schemas import ProcessedDocument
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from src.retrieval.reranker import CrossEncoderReranker
from src.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger("api")

app_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize heavy ML models and vector/BM25 indexes once at API startup."""
    logger.info("Initializing NASA Research Intelligence API resources...")
    json_files = sorted(settings.processed_data_dir.glob("*.json"))
    docs = [ProcessedDocument(**json.loads(p.read_text(encoding="utf-8"))) for p in json_files]

    chunker = SectionAwareChunker(max_chunk_size=1200, chunk_overlap=150)
    chunks = [c for doc in docs for c in chunker.chunk_document(doc)]

    embedder = EmbeddingService(model_name="all-MiniLM-L6-v2")
    store = QdrantVectorStore()
    bm25 = BM25Retriever(chunks)
    reranker = CrossEncoderReranker()

    collection_name = store.build_collection_name(chunker.strategy_name, embedder.model_name)
    retriever = HybridRetriever(
        collection_name=collection_name,
        embedder=embedder,
        vector_store=store,
        bm25_retriever=bm25,
        reranker=reranker,
    )

    app_state["retriever"] = retriever
    app_state["store"] = store
    app_state["doc_count"] = len(docs)
    app_state["chunk_count"] = len(chunks)
    logger.info("API startup complete and ready to serve queries.")
    yield

    logger.info("Shutting down API and closing Qdrant client...")
    store.close()


app = FastAPI(
    title="NASA Research Intelligence RAG API",
    description="Domain-specific Retrieval-Augmented Generation API over NASA NTRS technical reports.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Research question about NASA Mars studies")
    provider: ProviderName = "gemini"
    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: str | None = None


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "indexed_documents": app_state.get("doc_count", 0),
        "indexed_chunks": app_state.get("chunk_count", 0),
    }


@app.post("/ask", response_model=RagAnswerResult)
def ask_question(req: QueryRequest) -> RagAnswerResult:
    retriever: HybridRetriever | None = app_state.get("retriever")
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever is not initialized yet.")

    try:
        llm_client = get_llm_client(provider=req.provider)
        pipeline = NasaRagPipeline(retriever=retriever, llm_client=llm_client)
        return pipeline.ask(
            question=req.question,
            retrieval_mode=req.retrieval_mode,
            top_k=req.top_k,
            document_id=req.document_id,
        )
    except Exception as exc:
        logger.exception("Error processing RAG request")
        raise HTTPException(status_code=500, detail=str(exc)) from exc