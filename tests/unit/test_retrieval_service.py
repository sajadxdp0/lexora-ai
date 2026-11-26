"""Tests for async retrieval, filtering, and vector source metadata."""

import threading

import pytest

from app.services.retrieval_service import RetrievalService


class _FakeEmbeddings:
    def __init__(self):
        self.sync_queries = []
        self.async_queries = []

    def embed_query(self, query):
        self.sync_queries.append(query)
        return [1.0, 0.0]

    async def embed_query_async(self, query):
        self.async_queries.append(query)
        return [1.0, 0.0]


class _FakeVectorStore:
    def __init__(self, results=None):
        self.results = results or []
        self.calls = []
        self.search_threads = []

    def search(self, query_vector, k=4, document_ids=None):
        self.calls.append((query_vector, k, document_ids))
        self.search_threads.append(threading.get_ident())
        return self.results


def _results():
    return [
        {
            "text": "Relevant document text",
            "document_id": "document-a",
            "vector_id": "vec-a",
            "score": 0.25,
        },
        {
            "text": "Another relevant document",
            "document_id": "document-b",
            "vector_id": "vec-b",
            "score": 0.5,
        },
    ]


def test_sync_context_includes_vector_ids():
    embeddings = _FakeEmbeddings()
    vectors = _FakeVectorStore(_results())
    service = RetrievalService("user", embeddings, vectors)

    context, sources = service.get_context("question", document_ids=["document-a"])

    assert "Relevant document text" in context
    assert sources[0]["vector_id"] == "vec-a"
    assert sources[0]["document_id"] == "document-a"
    assert embeddings.sync_queries == ["question"]
    assert vectors.calls[0][2] == ["document-a"]


@pytest.mark.asyncio
async def test_async_context_uses_async_embeddings_and_threaded_faiss():
    embeddings = _FakeEmbeddings()
    vectors = _FakeVectorStore(_results())
    service = RetrievalService("user", embeddings, vectors)
    calling_thread = threading.get_ident()

    context, sources = await service.get_context_async("question", k=1, document_ids=["document-b"])

    assert "Another relevant document" in context
    assert sources == [
        {
            "document_id": "document-b",
            "vector_id": "vec-b",
            "text": "Another relevant document",
            "score": 0.5,
        }
    ]
    assert embeddings.async_queries == ["question"]
    assert embeddings.sync_queries == []
    assert vectors.calls[0][1] == 2
    assert vectors.calls[0][2] == ["document-b"]
    assert vectors.search_threads[0] != calling_thread


@pytest.mark.asyncio
async def test_async_context_returns_empty_sources_without_results():
    service = RetrievalService("user", _FakeEmbeddings(), _FakeVectorStore([]))
    assert await service.get_context_async("question") == ("", [])


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["", "   ", None])
async def test_retrieval_rejects_empty_queries(query):
    service = RetrievalService("user", _FakeEmbeddings(), _FakeVectorStore([]))
    with pytest.raises(ValueError, match="query"):
        await service.get_context_async(query)


@pytest.mark.asyncio
@pytest.mark.parametrize("k", [0, -1, True])
async def test_retrieval_rejects_invalid_result_limits(k):
    service = RetrievalService("user", _FakeEmbeddings(), _FakeVectorStore([]))
    with pytest.raises(ValueError, match="k"):
        await service.get_context_async("question", k=k)
