"""Chat service for conversations, retrieval, and message persistence."""

import asyncio
import hashlib
from typing import Any, AsyncGenerator
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.exceptions import NotFoundError, ServiceUnavailableError
from app.core.logging import get_logger
from app.schemas.database import Conversation, Document, Message, User, utc_now

logger = get_logger(__name__)

RETRIEVAL_TOP_K = 4
settings = get_settings()
RETRIEVAL_CACHE_TTL_SECONDS = settings.retrieval_cache_ttl_seconds
RESPONSE_ERROR_MESSAGE = "Unable to complete the response. Please try again."
INTERRUPTED_ERROR_MESSAGE = "Response interrupted"


def _title_from_content(content: str) -> str:
    """Derive a conversation title from the opening message."""
    normalized = content.strip()
    return normalized[:50] + "..." if len(normalized) > 50 else normalized


def _new_user_message(conversation: Conversation, user_id: str, content: str) -> Message:
    """Build the persisted user-message row for a chat turn."""
    return Message(
        id=str(uuid4()),
        conversation_id=conversation.id,
        user_id=user_id,
        role="user",
        content=content,
        status="complete",
    )


def _new_assistant_message(
    conversation: Conversation,
    user_id: str,
    content: str,
    sources: list[dict[str, Any]],
    *,
    status: str,
    error_message: str | None = None,
) -> Message:
    """Build an assistant row with an explicit terminal status."""
    return Message(
        id=str(uuid4()),
        conversation_id=conversation.id,
        user_id=user_id,
        role="assistant",
        content=content,
        sources=sources,
        status=status,
        error_message=error_message,
    )


class ChatService:
    """Orchestrate authorized retrieval, async generation, and message persistence."""

    def __init__(self, db: AsyncSession, user: User):
        self.db = db
        self.user = user

    async def create_message(
        self,
        content: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> tuple[Message, Message]:
        """Create a user turn and persist its completed or failed assistant response."""
        logger.info(
            "chat_message_started",
            user_id=self.user.id,
            conversation_id=conversation_id,
        )

        conversation, documents, normalized_document_ids = await self._prepare_turn(
            content, conversation_id, document_ids
        )
        user_message = await self._persist_user_message(conversation, content)
        sources: list[dict[str, Any]] = []

        try:
            context, sources = await self._retrieve_context(
                content,
                normalized_document_ids,
                documents,
            )
            chat_history = await self._get_chat_history(conversation.id)

            from app.services.llm_service import get_llm_service

            llm_service = get_llm_service()
            response = await llm_service.generate_async(
                query=content,
                context=context,
                chat_history=chat_history,
            )
        except asyncio.CancelledError:
            await self._persist_assistant_message(
                conversation,
                "",
                sources,
                status="interrupted",
                error_message=INTERRUPTED_ERROR_MESSAGE,
            )
            raise
        except ServiceUnavailableError as exc:
            await self._persist_assistant_message(
                conversation,
                "",
                sources,
                status="failed",
                error_message=exc.message,
            )
            raise
        except Exception:
            await self._persist_assistant_message(
                conversation,
                "",
                sources,
                status="failed",
                error_message=RESPONSE_ERROR_MESSAGE,
            )
            raise

        assistant_message = await self._persist_assistant_message(
            conversation,
            response,
            sources,
            status="complete",
        )
        await self.db.refresh(user_message)

        logger.info(
            "chat_message_completed",
            user_id=self.user.id,
            conversation_id=conversation.id,
        )
        return user_message, assistant_message

    async def create_message_stream(
        self,
        content: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> AsyncGenerator[tuple[Message, dict[str, Any]], None]:
        """Stream source/chunk events and persist a terminal assistant message."""
        logger.info(
            "chat_stream_started",
            user_id=self.user.id,
            conversation_id=conversation_id,
        )

        conversation, documents, normalized_document_ids = await self._prepare_turn(
            content, conversation_id, document_ids
        )
        user_message = await self._persist_user_message(conversation, content)
        sources: list[dict[str, Any]] = []
        full_response = ""

        try:
            context, sources = await self._retrieve_context(
                content,
                normalized_document_ids,
                documents,
            )
            chat_history = await self._get_chat_history(conversation.id)

            from app.services.llm_service import get_llm_service

            llm_service = get_llm_service()
            yield user_message, {"type": "sources", "sources": sources}

            async for chunk in llm_service.generate_stream(
                query=content,
                context=context,
                chat_history=chat_history,
            ):
                full_response += chunk
                yield user_message, {"type": "chunk", "content": chunk}
        except (asyncio.CancelledError, GeneratorExit):
            await self._persist_assistant_message(
                conversation,
                full_response,
                sources,
                status="interrupted",
                error_message=INTERRUPTED_ERROR_MESSAGE,
            )
            raise
        except ServiceUnavailableError as exc:
            await self._persist_assistant_message(
                conversation,
                full_response,
                sources,
                status="failed",
                error_message=exc.message,
            )
            raise
        except Exception:
            await self._persist_assistant_message(
                conversation,
                full_response,
                sources,
                status="failed",
                error_message=RESPONSE_ERROR_MESSAGE,
            )
            raise

        await self._persist_assistant_message(
            conversation,
            full_response,
            sources,
            status="complete",
        )

        logger.info(
            "chat_stream_completed",
            user_id=self.user.id,
            conversation_id=conversation.id,
        )

    async def _prepare_turn(
        self,
        content: str,
        conversation_id: str | None,
        document_ids: list[str] | None,
    ) -> tuple[Conversation, dict[str, Document], list[str] | None]:
        """Validate access before creating a conversation or persisting a turn."""
        conversation = (
            await self.get_conversation(conversation_id) if conversation_id is not None else None
        )
        documents = await self._validate_document_ids(document_ids)
        normalized_document_ids = list(documents) if document_ids else None

        if conversation is None:
            conversation = Conversation(
                id=str(uuid4()),
                user_id=self.user.id,
                title=_title_from_content(content),
            )
            self.db.add(conversation)
        elif not conversation.title or conversation.title == "New Conversation":
            conversation.title = _title_from_content(content)

        return conversation, documents, normalized_document_ids

    async def _persist_user_message(self, conversation: Conversation, content: str) -> Message:
        user_message = _new_user_message(conversation, self.user.id, content)
        conversation.updated_at = utc_now()
        self.db.add(user_message)
        await self.db.commit()
        await self.db.refresh(conversation)
        await self.db.refresh(user_message)
        return user_message

    async def _persist_assistant_message(
        self,
        conversation: Conversation,
        content: str,
        sources: list[dict[str, Any]],
        *,
        status: str,
        error_message: str | None = None,
    ) -> Message:
        assistant_message = _new_assistant_message(
            conversation,
            self.user.id,
            content,
            sources,
            status=status,
            error_message=error_message,
        )
        conversation.updated_at = utc_now()
        self.db.add(assistant_message)
        await self.db.commit()
        await self.db.refresh(assistant_message)
        return assistant_message

    async def _validate_document_ids(
        self,
        document_ids: list[str] | None,
    ) -> dict[str, Document]:
        """Require every requested document to belong to the user and be completed."""
        normalized_ids = list(dict.fromkeys(document_ids or []))
        if not normalized_ids:
            return {}

        result = await self.db.execute(
            select(Document).where(
                Document.id.in_(normalized_ids),
                Document.user_id == self.user.id,
            )
        )
        documents = {document.id: document for document in result.scalars().all()}
        if len(documents) != len(normalized_ids) or any(
            document.status != "completed" for document in documents.values()
        ):
            raise NotFoundError("One or more documents were not found or are not ready")

        return documents

    async def _retrieve_context(
        self,
        query: str,
        document_ids: list[str] | None,
        documents: dict[str, Document],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve context asynchronously, using the user-scoped soft cache."""
        from app.services.cache_service import get_cache_service
        from app.services.retrieval_service import get_retrieval_service

        cache_service = await get_cache_service()
        doc_filter = "_".join(sorted(document_ids)) if document_ids else "all"
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        cache_key = f"retrieval:{self.user.id}:{query_hash}:{doc_filter}"
        cached = await cache_service.get(cache_key)

        if (
            isinstance(cached, dict)
            and isinstance(cached.get("context"), str)
            and isinstance(cached.get("sources"), list)
        ):
            sources = await self._add_source_filenames(cached["sources"], documents)
            return cached["context"], sources

        retrieval_service = get_retrieval_service(self.user.id)
        context, sources = await retrieval_service.get_context_async(
            query,
            k=RETRIEVAL_TOP_K,
            document_ids=document_ids,
        )
        sources = await self._add_source_filenames(sources, documents)

        await cache_service.set(
            cache_key,
            {"context": context, "sources": sources},
            expire=RETRIEVAL_CACHE_TTL_SECONDS,
        )
        return context, sources

    async def _add_source_filenames(
        self,
        sources: list[dict[str, Any]],
        documents: dict[str, Document],
    ) -> list[dict[str, Any]]:
        """Attach canonical filenames and omit sources outside the authorized scope."""
        source_ids = {
            source["document_id"]
            for source in sources
            if isinstance(source, dict) and isinstance(source.get("document_id"), str)
        }
        if not source_ids:
            return []

        if documents:
            filenames = {doc_id: document.filename for doc_id, document in documents.items()}
        else:
            result = await self.db.execute(
                select(Document).where(
                    Document.id.in_(source_ids),
                    Document.user_id == self.user.id,
                    Document.status == "completed",
                )
            )
            filenames = {document.id: document.filename for document in result.scalars().all()}

        return [
            {**source, "filename": filenames[source["document_id"]]}
            for source in sources
            if isinstance(source, dict)
            and isinstance(source.get("document_id"), str)
            and source["document_id"] in filenames
        ]

    async def _get_chat_history(
        self,
        conversation_id: str,
        limit: int = 10,
    ) -> list[tuple[str, str]]:
        """Return only chronological, complete user/assistant pairs for this user."""
        result = await self.db.execute(
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.user_id == self.user.id,
                Message.status == "complete",
                Message.role.in_(("user", "assistant")),
            )
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        messages = result.scalars().all()

        history: list[tuple[str, str]] = []
        pending_user_message: str | None = None
        for message in messages:
            if message.role == "user":
                pending_user_message = message.content
            elif message.role == "assistant" and pending_user_message is not None:
                history.append((pending_user_message, message.content))
                pending_user_message = None

        return history[-limit:]

    async def get_conversation(self, conversation_id: str) -> Conversation:
        """Get a conversation only when it belongs to the current user."""
        result = await self.db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == self.user.id,
            )
        )
        conversation = result.scalar_one_or_none()
        if conversation is None:
            raise NotFoundError("Conversation not found")
        return conversation

    async def list_conversations(self, skip: int = 0, limit: int = 20) -> list[Conversation]:
        """List the current user's conversations by most recent message activity."""
        result = await self.db.execute(
            select(Conversation)
            .where(Conversation.user_id == self.user.id)
            .order_by(Conversation.updated_at.desc(), Conversation.id.asc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def delete_conversation(self, conversation_id: str) -> None:
        """Delete an owned conversation and its messages."""
        conversation = await self.get_conversation(conversation_id)
        await self.db.delete(conversation)
        await self.db.commit()


def get_chat_service(db: AsyncSession, user: User) -> ChatService:
    """Factory function to create a chat service."""
    return ChatService(db, user)
