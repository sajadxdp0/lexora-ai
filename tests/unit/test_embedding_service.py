"""Embedding batching, ordering, and validation tests."""

from types import SimpleNamespace

import pytest

from app.services.embedding_service import EmbeddingService


class FakeEmbeddingsAPI:
    def __init__(self, batches):
        self.batches = list(batches)
        self.calls = []

    async def create(self, input, **options):
        self.calls.append((list(input), options))
        vectors = self.batches.pop(0)
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=vector)
                for index, vector in reversed(list(enumerate(vectors)))
            ]
        )


def _service_with_async_client(api: FakeEmbeddingsAPI) -> EmbeddingService:
    service = EmbeddingService(dimensions=2, batch_size=2)
    service.__dict__["_async_client"] = SimpleNamespace(embeddings=api)
    return service


@pytest.mark.asyncio
async def test_document_embeddings_are_batched_and_reordered():
    api = FakeEmbeddingsAPI(
        [
            [[0.0, 1.0], [1.0, 0.0]],
            [[0.5, 0.5]],
        ]
    )
    service = _service_with_async_client(api)

    result = await service.embed_documents_async(["one", "two", "three"])

    assert result == [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]
    assert [len(call[0]) for call in api.calls] == [2, 1]
    assert api.calls[0][1]["dimensions"] == 2


@pytest.mark.asyncio
async def test_query_embedding_uses_configured_dimensions():
    api = FakeEmbeddingsAPI([[[0.25, 0.75]]])
    service = _service_with_async_client(api)

    assert await service.embed_query_async("question") == [0.25, 0.75]
    assert api.calls == [(["question"], {"model": service.model_name, "dimensions": 2})]


@pytest.mark.asyncio
async def test_wrong_embedding_dimension_is_rejected():
    api = FakeEmbeddingsAPI([[[1.0, 0.0, 0.0]]])
    service = _service_with_async_client(api)

    with pytest.raises(ValueError, match="dimension 3"):
        await service.embed_documents_async(["one"])
