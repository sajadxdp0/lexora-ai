"""Synchronous and asynchronous retrieval over durable user vectors."""

import asyncio
from typing import Any

from app.core.logging import get_logger
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.vector_service import VectorStore, get_vector_store

logger = get_logger(__name__)


class RetrievalService:
    """Retrieve relevant document chunks and build source-aware context."""

    def __init__(
        self,
        user_id: str,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.user_id = user_id
        self.embedding_service = embedding_service or get_embedding_service()
        self.vector_store = vector_store or get_vector_store(user_id)

    @staticmethod
    def _validate_request(query: str, k: int) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")

    def retrieve(
        self,
        query: str,
        k: int = 4,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the best eligible chunks synchronously."""
        self._validate_request(query, k)
        logger.info("retrieval_started", user_id=self.user_id, query=query[:100])
        query_embedding = self.embedding_service.embed_query(query)
        results = self.vector_store.search(
            query_vector=query_embedding,
            k=k * 2,
            document_ids=document_ids,
        )
        return self._filter_and_rank(results, k, document_ids)

    async def retrieve_async(
        self,
        query: str,
        k: int = 4,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Use async embeddings and move FAISS work off the event loop."""
        self._validate_request(query, k)
        logger.info("retrieval_started", user_id=self.user_id, query=query[:100])
        query_embedding = await self.embedding_service.embed_query_async(query)
        results = await asyncio.to_thread(
            self.vector_store.search,
            query_embedding,
            k=k * 2,
            document_ids=document_ids,
        )
        return self._filter_and_rank(results, k, document_ids)

    def _filter_and_rank(
        self,
        results: list[dict[str, Any]],
        k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Keep the best eligible chunk per document, then apply the result limit."""
        allowed = set(document_ids) if document_ids is not None else None
        unique_by_doc: dict[str, dict[str, Any]] = {}
        for result in results:
            if allowed is not None and result["document_id"] not in allowed:
                continue
            unique_by_doc.setdefault(result["document_id"], result)
        return sorted(unique_by_doc.values(), key=lambda item: item["score"])[:k]

    @staticmethod
    def _build_context(
        results: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        if not results:
            return "", []

        context_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        for index, result in enumerate(results):
            context_parts.append(f"[Document {index + 1}]\n{result['text'][:1000]}")
            sources.append(
                {
                    "document_id": result["document_id"],
                    "vector_id": result["vector_id"],
                    "text": result["text"][:200],
                    "score": result["score"],
                }
            )
        return "\n\n".join(context_parts), sources

    def get_context(
        self,
        query: str,
        k: int = 4,
        document_ids: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return context and source metadata synchronously."""
        return self._build_context(self.retrieve(query, k=k, document_ids=document_ids))

    async def get_context_async(
        self,
        query: str,
        k: int = 4,
        document_ids: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return context without blocking the event loop on OpenAI or FAISS."""
        results = await self.retrieve_async(query, k=k, document_ids=document_ids)
        return self._build_context(results)


def get_retrieval_service(user_id: str) -> RetrievalService:
    """Factory function to get retrieval service instance."""
    return RetrievalService(user_id)
