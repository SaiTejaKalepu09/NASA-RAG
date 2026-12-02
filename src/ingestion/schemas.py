from pydantic import BaseModel, Field


class NasaDocumentMetadata(BaseModel):
    """Standardized metadata contract for an ingested NASA NTRS research paper."""

    document_id: str = Field(..., description="Unique NASA NTRS citation ID")
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    published_date: str | None = None
    document_type: str | None = None
    subject_categories: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    source_url: str
    pdf_url: str
    local_pdf_path: str | None = None