from typing import Any
from pydantic import BaseModel, Field
from src.config.logger import get_logger
from src.generation.llm_service import BaseLLMClient, LLMResponse
from src.generation.prompt_templates import SYSTEM_PROMPT, build_user_prompt
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode

logger = get_logger(__name__)


class CitationSource(BaseModel):
    """Structured source citation returned alongside a RAG answer."""

    source_number: int
    chunk_id: str
    document_id: str
    title: str
    section_title: str
    page_start: int
    page_end: int
    source_url: str
    relevance_score: float
    excerpt: str


class RagAnswerResult(BaseModel):
    """Complete end-to-end RAG response with grounded answer and traceable sources."""

    question: str
    retrieval_mode: str
    llm_response: LLMResponse
    sources: list[CitationSource] = Field(default_factory=list)


class NasaRagPipeline:
    """End-to-end NASA Research Intelligence RAG orchestrator."""

    def __init__(self, retriever: HybridRetriever, llm_client: BaseLLMClient) -> None:
        self.retriever = retriever
        self.llm_client = llm_client

    def ask(
        self,
        question: str,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        document_id: str | None = None,
    ) -> RagAnswerResult:
        retrieved = self.retriever.retrieve(
            query=question,
            mode=retrieval_mode,
            top_k=top_k,
            document_id=document_id,
        )

        user_prompt = build_user_prompt(question, retrieved)
        llm_resp = self.llm_client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        sources: list[CitationSource] = []
        for idx, item in enumerate(retrieved, start=1):
            score = (
                item.get("rerank_score")
                if item.get("rerank_score") is not None
                else item.get("rrf_score")
                if item.get("rrf_score") is not None
                else item.get("score", 0.0)
            )
            sources.append(
                CitationSource(
                    source_number=idx,
                    chunk_id=str(item.get("chunk_id", "")),
                    document_id=str(item.get("document_id", "")),
                    title=str(item.get("title", "")),
                    section_title=str(item.get("section_title", "General")),
                    page_start=int(item.get("page_start", 1)),
                    page_end=int(item.get("page_end", 1)),
                    source_url=str(item.get("source_url", "")),
                    relevance_score=float(score),
                    excerpt=str(item.get("text", ""))[:300],
                )
            )

        return RagAnswerResult(
            question=question,
            retrieval_mode=retrieval_mode,
            llm_response=llm_resp,
            sources=sources,
        )