import re
import unicodedata


class ScientificTextCleaner:
    """Cleans extracted PDF text while preserving scientific structure and headings."""

    # Matches words broken across line endings (e.g., "propul-\nsion" -> "propulsion")
    _HYPHEN_BREAK_RE = re.compile(r"([a-zA-Z]{2,})-\n([a-zA-Z]{2,})")
    # Matches 3+ consecutive newlines
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    # Matches standalone page numbers on their own line
    _STANDALONE_PAGE_NUM_RE = re.compile(r"^\s*(?:Page\s+)?\d{1,4}\s*$", re.MULTILINE | re.IGNORECASE)

    def clean(self, text: str) -> str:
        if not text:
            return ""

        # 1. Normalize Unicode ligatures (e.g., ﬁ -> fi, ﬂ -> fl)
        text = unicodedata.normalize("NFKC", text)

        # 2. Remove null bytes and non-printable control characters (keep \n and \t)
        text = "".join(ch for ch in text if ch in ("\n", "\t") or ord(ch) >= 32)

        # 3. Rejoin hyphenated words split across line breaks
        text = self._HYPHEN_BREAK_RE.sub(r"\1\2", text)

        # 4. Strip isolated page number lines
        text = self._STANDALONE_PAGE_NUM_RE.sub("", text)

        # 5. Trim trailing spaces per line and collapse excessive blank lines
        lines = [line.rstrip() for line in text.splitlines()]
        text = "\n".join(lines)
        text = self._MULTI_NEWLINE_RE.sub("\n\n", text)

        return text.strip()