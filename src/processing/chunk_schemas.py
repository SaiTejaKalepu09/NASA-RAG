from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Unified chunk representation produced by any chunking strategy."""

    chunk_id: str
    document_id: str
    title: str
    published_date: str | None = None
    source_url: str
    strategy_name: str
    chunk_index: int
    section_title: str = "General"
    page_start: int
    page_end: int
    char_count: int
    word_count: int
    text: str
    metadata: dict = Field(default_factory=dict)