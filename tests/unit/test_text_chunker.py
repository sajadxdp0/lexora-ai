"""Tests for bounded, boundary-aware chunking with real overlap."""

import pytest

from app.utils.text_chunker import SemanticChunker, TextChunker


class TestTextChunker:
    def test_chunk_empty_text(self):
        assert TextChunker(chunk_size=100, chunk_overlap=0).chunk_text("") == []

    def test_chunk_text_shorter_than_chunk_size(self):
        chunker = TextChunker(chunk_size=100, chunk_overlap=0)
        text = "This is a short text."
        assert chunker.chunk_text(text) == [text]

    def test_chunk_text_prefers_sentence_boundaries(self):
        chunker = TextChunker(chunk_size=20, chunk_overlap=0)
        text = "First sentence. Second sentence. Third sentence."
        chunks = chunker.chunk_text(text)
        assert chunks == ["First sentence.", "Second sentence.", "Third sentence."]

    def test_chunk_text_preserves_words_when_no_overlap_is_requested(self):
        chunker = TextChunker(chunk_size=10, chunk_overlap=0)
        chunks = chunker.chunk_text("Hello world test")
        assert " ".join(chunks) == "Hello world test"
        assert all(len(chunk) <= 10 for chunk in chunks)

    def test_chunk_text_carries_exact_character_overlap(self):
        chunker = TextChunker(chunk_size=10, chunk_overlap=3, separators=[""])
        chunks = chunker.chunk_text("abcdefghijklmnopqrstuvwxyz")
        assert chunks == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
        for previous, current in zip(chunks, chunks[1:]):
            assert current.startswith(previous[-3:])

    def test_long_words_are_hard_split_without_exceeding_limit(self):
        chunker = TextChunker(chunk_size=5, chunk_overlap=2, separators=[""])
        chunks = chunker.chunk_text("abcdefghij")
        assert chunks == ["abcde", "defgh", "ghij"]
        assert all(len(chunk) <= 5 for chunk in chunks)

    def test_chunk_by_paragraphs_preserves_boundaries_and_limits(self):
        chunker = TextChunker(chunk_size=20, chunk_overlap=0)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = chunker.chunk_by_paragraphs(text)
        assert chunks[0] == "First paragraph."
        assert all(len(chunk) <= 20 for chunk in chunks)

    @pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
    def test_invalid_chunk_size_is_rejected(self, chunk_size):
        with pytest.raises(ValueError, match="chunk_size"):
            TextChunker(chunk_size=chunk_size, chunk_overlap=0)

    @pytest.mark.parametrize("chunk_overlap", [-1, 10, 11, True, 1.5])
    def test_invalid_chunk_overlap_is_rejected(self, chunk_overlap):
        with pytest.raises(ValueError, match="chunk_overlap"):
            TextChunker(chunk_size=10, chunk_overlap=chunk_overlap)


class TestSemanticChunker:
    def test_semantic_chunking(self):
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=0, min_sentences=2)
        text = (
            "This is the first sentence. This is the second sentence. "
            "This is the third sentence."
        )
        assert chunker.chunk_text(text)

    def test_semantic_chunking_complete_thoughts(self):
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=0, min_sentences=1)
        text = "Hello world. How are you?"
        chunks = chunker.chunk_text(text)
        assert chunks == [text]
        assert chunks[0].endswith("?")

    def test_semantic_chunker_enforces_size_for_long_sentences(self):
        chunker = SemanticChunker(chunk_size=12, chunk_overlap=3, min_sentences=1)
        chunks = chunker.chunk_text("Averylongsentencewithoutspaces.")
        assert all(len(chunk) <= 12 for chunk in chunks)
        assert len(chunks) > 1

    def test_invalid_min_sentences_is_rejected(self):
        with pytest.raises(ValueError, match="min_sentences"):
            SemanticChunker(chunk_size=20, chunk_overlap=2, min_sentences=0)
