"""OpenAI embedding service with synchronous and asynchronous clients."""

import math
from functools import cached_property, lru_cache
from typing import Any, Optional

from openai import AsyncOpenAI, OpenAI

from app.config import get_settings

settings = get_settings()


class EmbeddingService:
    """Generate OpenAI embeddings without constructing unused SDK clients."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimensions: Optional[int] = None,
        batch_size: Optional[int] = None,
    ):
        self.model_name = model_name or settings.openai_embedding_model
        self.dimension = settings.openai_embedding_dimensions if dimensions is None else dimensions
        self.batch_size = settings.embedding_batch_size if batch_size is None else batch_size

        if (
            not isinstance(self.dimension, int)
            or isinstance(self.dimension, bool)
            or self.dimension <= 0
        ):
            raise ValueError("Embedding dimensions must be a positive integer")
        if (
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or self.batch_size <= 0
        ):
            raise ValueError("Embedding batch size must be a positive integer")
        if self.model_name.startswith("text-embedding-ada") and self.dimension != 1536:
            raise ValueError("text-embedding-ada-002 only supports 1536 dimensions")

    @cached_property
    def _sync_client(self) -> OpenAI:
        return OpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.openai_request_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )

    @cached_property
    def _async_client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.openai_request_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )

    def _request_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"model": self.model_name}
        if self.model_name.startswith("text-embedding-3"):
            options["dimensions"] = self.dimension
        return options

    @staticmethod
    def _validate_texts(texts: list[str]) -> None:
        if not isinstance(texts, list):
            raise ValueError("Embedding inputs must be a list of strings")
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Embedding input at index {index} must be a non-empty string")

    def _validate_embeddings(
        self,
        embeddings: list[list[float]],
        expected_count: int,
    ) -> list[list[float]]:
        if len(embeddings) != expected_count:
            raise ValueError(
                f"OpenAI returned {len(embeddings)} embeddings for {expected_count} inputs"
            )

        validated: list[list[float]] = []
        for index, embedding in enumerate(embeddings):
            if len(embedding) != self.dimension:
                raise ValueError(
                    f"Embedding {index} has dimension {len(embedding)}; "
                    f"expected {self.dimension}"
                )
            vector = [float(value) for value in embedding]
            if not all(math.isfinite(value) for value in vector):
                raise ValueError(f"Embedding {index} contains non-finite values")
            validated.append(vector)
        return validated

    def _ordered_embeddings(self, response_data: list, expected_count: int) -> list[list[float]]:
        if len(response_data) != expected_count:
            raise ValueError(
                f"OpenAI returned {len(response_data)} embeddings for {expected_count} inputs"
            )

        ordered: list[list[float] | None] = [None] * expected_count
        for item in response_data:
            index = item.index
            if not isinstance(index, int) or index < 0 or index >= expected_count:
                raise ValueError("OpenAI returned an invalid embedding index")
            if ordered[index] is not None:
                raise ValueError("OpenAI returned duplicate embedding indices")
            ordered[index] = list(item.embedding)

        if any(vector is None for vector in ordered):
            raise ValueError("OpenAI returned embeddings out of order")
        return [vector for vector in ordered if vector is not None]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents in bounded batches, preserving input order."""
        self._validate_texts(texts)
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._sync_client.embeddings.create(
                input=batch,
                **self._request_options(),
            )
            embeddings.extend(self._ordered_embeddings(list(response.data), len(batch)))

        return self._validate_embeddings(embeddings, len(texts))

    def embed_query(self, text: str) -> list[float]:
        """Embed one query synchronously."""
        return self.embed_documents([text])[0]

    async def embed_documents_async(self, texts: list[str]) -> list[list[float]]:
        """Embed documents asynchronously in bounded, ordered batches."""
        self._validate_texts(texts)
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await self._async_client.embeddings.create(
                input=batch,
                **self._request_options(),
            )
            embeddings.extend(self._ordered_embeddings(list(response.data), len(batch)))

        return self._validate_embeddings(embeddings, len(texts))

    async def embed_query_async(self, text: str) -> list[float]:
        """Embed one query asynchronously."""
        return (await self.embed_documents_async([text]))[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the process-wide embedding service and reuse its lazy clients."""
    return EmbeddingService()
