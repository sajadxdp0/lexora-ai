"""Boundary-aware text chunking with deterministic character overlap."""

import re
from typing import Optional


class TextChunker:
    """Split text into bounded chunks, preferring semantic boundaries."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[list[str]] = None,
    ):
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if (
            not isinstance(chunk_overlap, int)
            or isinstance(chunk_overlap, bool)
            or chunk_overlap < 0
            or chunk_overlap >= chunk_size
        ):
            raise ValueError("chunk_overlap must be an integer between 0 and chunk_size - 1")
        if separators is not None and (
            not isinstance(separators, list)
            or any(not isinstance(separator, str) for separator in separators)
        ):
            raise ValueError("separators must be a list of strings")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            "; ",
            ", ",
            " ",
            "",
        ]

    def chunk_text(self, text: str) -> list[str]:
        """Split normalized text and carry real overlap into each next chunk."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if not text or not text.strip():
            return []

        chunks: list[str] = []
        self._split_text(self._normalize_text(text), chunks)
        return [chunk for chunk in chunks if chunk]

    def _normalize_text(self, text: str) -> str:
        """Collapse horizontal whitespace while retaining paragraph boundaries."""
        normalized = re.sub(r"[^\S\n]+", " ", text).strip()
        return re.sub(r"\n{3,}", "\n\n", normalized)

    def _split_text(self, text: str, chunks: list[str]) -> None:
        """Slide over text, ending at the best available semantic boundary."""
        start = 0
        text_length = len(text)
        while start < text_length:
            limit = min(start + self.chunk_size, text_length)
            end = limit

            if limit < text_length:
                for separator in self.separators:
                    if not separator:
                        break
                    boundary = text.rfind(separator, start, limit)
                    if boundary >= start:
                        candidate = boundary + len(separator)
                        if start < candidate <= limit:
                            end = candidate
                            break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_length:
                break

            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start

    def chunk_by_paragraphs(self, text: str) -> list[str]:
        """Use paragraph-aware splitting with the same size and overlap limits."""
        return self.chunk_text(text)


class SemanticChunker(TextChunker):
    """Prefer sentence and paragraph boundaries while enforcing hard limits."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_sentences: int = 2,
    ):
        if (
            not isinstance(min_sentences, int)
            or isinstance(min_sentences, bool)
            or min_sentences <= 0
        ):
            raise ValueError("min_sentences must be a positive integer")
        super().__init__(chunk_size, chunk_overlap)
        self.min_sentences = min_sentences
        self.sentence_pattern = re.compile(
            r"(?<=[.!?])\s+|(?<=\n)\s*",
            re.MULTILINE,
        )
        self.separators = [". ", "? ", "! ", "\n\n", "\n", "; ", ", ", " ", ""]

    def _is_complete_thought(self, sentences: list[str]) -> bool:
        """Return whether the supplied sentences end at a thought boundary."""
        if len(sentences) < self.min_sentences:
            return False
        return sentences[-1].strip().endswith((".", "!", "?"))
