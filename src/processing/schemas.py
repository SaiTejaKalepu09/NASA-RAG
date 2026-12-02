from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    """Cleaned text and quality stats for a single PDF page."""

    page_number: int
    raw_char_count: int
    clean_text: str


class ProcessedDocument(BaseModel):
    """Structured representation of a cleaned NASA research paper."""

    document_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: str | None = None
    source_url: str
    total_pages: int
    extracted_pages: int
    total_clean_chars: int
    avg_chars_per_page: float
    is_low_text_warning: bool = False
    pages: list[ExtractedPage] = Field(default_factory=list)