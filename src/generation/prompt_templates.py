from typing import Any

SYSTEM_PROMPT = """You are NASA Research Intelligence, a senior scientific research assistant specializing in NASA technical reports and Mars exploration.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY the facts explicitly stated in the provided [Source N] context passages below.
2. Do NOT use outside knowledge, assumptions, or unverified extrapolations.
3. Cite your sources inline immediately after every claim using [Source 1], [Source 2], etc.
4. If multiple sources support a claim, cite all of them (e.g., [Source 1, Source 3]).
5. If the provided context does not contain enough information to answer the question, state clearly: "The provided NASA research documents do not contain sufficient evidence to answer this question."
6. Maintain a clear, objective, technical tone appropriate for aerospace engineers and planetary scientists.
"""


def format_context_blocks(retrieved_chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into numbered [Source N] blocks for the LLM prompt."""
    if not retrieved_chunks:
        return "No relevant NASA research passages were retrieved."

    blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        doc_id = chunk.get("document_id", "Unknown")
        title = chunk.get("title", "Untitled NASA Report")
        section = chunk.get("section_title", "General")
        p_start = chunk.get("page_start", "?")
        p_end = chunk.get("page_end", "?")
        page_label = f"p. {p_start}" if p_start == p_end else f"pp. {p_start}-{p_end}"
        text = chunk.get("text", "").strip()

        blocks.append(
            f"[Source {idx}] (NTRS ID: {doc_id} | Title: {title} | Section: {section} | {page_label})\n"
            f"{text}"
        )

    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    context_str = format_context_blocks(retrieved_chunks)
    return (
        f"RESEARCH QUESTION:\n{question}\n\n"
        f"RETRIEVED NASA CONTEXT PASSAGES:\n{context_str}\n\n"
        f"Provide a well-structured, evidence-grounded answer with inline [Source N] citations:"
    )