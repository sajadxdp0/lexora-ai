"""Unit tests for authorized async chat turns and message lifecycle behavior."""

import asyncio
from datetime import UTC, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError, ServiceUnavailableError
from app.schemas.database import Conversation, Document, Message, User, utc_now
from app.services.chat_service import (
    INTERRUPTED_ERROR_MESSAGE,
    RESPONSE_ERROR_MESSAGE,
    ChatService,
)


class _FakeCache:
    def __init__(self):
        self.values = {}
        self.get_calls = []
        self.set_calls = []

    async def get(self, key):
        self.get_calls.append(key)
        return self.values.get(key)

    async def set(self, key, value, expire=None):
        self.set_calls.append((key, value, expire))
        self.values[key] = value
        return True


class _FakeRetrieval:
    def __init__(self, context="document context", sources=None):
        self.context = context
        self.sources = sources or []
        self.calls = []

    async def get_context_async(self, query, k=4, document_ids=None):
        self.calls.append((query, k, document_ids))
        return self.context, self.sources


class _FakeLLM:
    def __init__(self, response="answer", chunks=None, error=None):
        self.response = response
        self.chunks = chunks or []
        self.error = error
        self.generate_async = AsyncMock(return_value=response)
        if error is not None:
            self.generate_async.side_effect = error
        self.stream_calls = []

    async def generate_stream(self, query, context, chat_history=None):
        self.stream_calls.append((query, context, chat_history))
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error


def _patch_chat_dependencies(monkeypatch, retrieval, llm, cache=None):
    from app.services import cache_service as cache_module
    from app.services import llm_service as llm_module
    from app.services import retrieval_service as retrieval_module

    cache = cache or _FakeCache()
    monkeypatch.setattr(cache_module, "get_cache_service", AsyncMock(return_value=cache))
    monkeypatch.setattr(retrieval_module, "get_retrieval_service", lambda user_id: retrieval)
    monkeypatch.setattr(llm_module, "get_llm_service", lambda: llm)
    return cache


def _document(user_id, document_id, filename, status="completed"):
    return Document(
        id=document_id,
        user_id=user_id,
        filename=filename,
        file_path=f"/tmp/{document_id}",
        file_type="txt",
        file_size=100,
        status=status,
        chunk_count=1,
    )


@pytest.mark.asyncio
async def test_get_chat_history_pairs_user_and_assistant_turns(
    db_session: AsyncSession,
    test_user: User,
):
    """Chat history should include paired complete user and assistant messages."""
    conversation = Conversation(
        id="conversation-history-test",
        user_id=test_user.id,
        title="History test",
    )
    db_session.add(conversation)

    base_time = utc_now()
    db_session.add_all(
        [
            Message(
                id="message-1",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="user",
                content="What is Lexora?",
                status="complete",
                created_at=base_time,
            ),
            Message(
                id="message-2",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="assistant",
                content="Lexora is a document QA platform.",
                status="complete",
                created_at=base_time + timedelta(seconds=1),
            ),
            Message(
                id="message-3",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="user",
                content="How does retrieval work?",
                status="complete",
                created_at=base_time + timedelta(seconds=2),
            ),
            Message(
                id="message-4",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="assistant",
                content="It searches embedded document chunks.",
                status="complete",
                created_at=base_time + timedelta(seconds=3),
            ),
        ]
    )
    await db_session.commit()

    service = ChatService(db_session, test_user)
    history = await service._get_chat_history(conversation.id)

    assert history == [
        ("What is Lexora?", "Lexora is a document QA platform."),
        ("How does retrieval work?", "It searches embedded document chunks."),
    ]


@pytest.mark.asyncio
async def test_get_chat_history_ignores_unanswered_user_message(
    db_session: AsyncSession,
    test_user: User,
):
    """The in-flight user message should not become a blank assistant turn."""
    conversation = Conversation(
        id="conversation-pending-test",
        user_id=test_user.id,
        title="Pending test",
    )
    db_session.add(conversation)

    base_time = utc_now()
    db_session.add_all(
        [
            Message(
                id="message-pending-1",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="user",
                content="First question",
                status="complete",
                created_at=base_time,
            ),
            Message(
                id="message-pending-2",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="assistant",
                content="First answer",
                status="complete",
                created_at=base_time + timedelta(seconds=1),
            ),
            Message(
                id="message-pending-3",
                conversation_id=conversation.id,
                user_id=test_user.id,
                role="user",
                content="Pending question",
                status="complete",
                created_at=base_time + timedelta(seconds=2),
            ),
        ]
    )
    await db_session.commit()

    service = ChatService(db_session, test_user)
    history = await service._get_chat_history(conversation.id)

    assert history == [("First question", "First answer")]


@pytest.mark.asyncio
async def test_get_chat_history_excludes_failed_and_interrupted_turns(
    db_session: AsyncSession,
    test_user: User,
):
    conversation = Conversation(
        id="conversation-incomplete-test",
        user_id=test_user.id,
        title="Incomplete turns",
    )
    db_session.add(conversation)
    base_time = utc_now()
    rows = [
        ("u1", "user", "First question", "complete"),
        ("a1", "assistant", "First answer", "complete"),
        ("u2", "user", "Failed question", "complete"),
        ("a2", "assistant", "Failed partial", "failed"),
        ("u3", "user", "Interrupted question", "complete"),
        ("a3", "assistant", "Interrupted partial", "interrupted"),
        ("u4", "user", "Last question", "complete"),
        ("a4", "assistant", "Last answer", "complete"),
    ]
    db_session.add_all(
        [
            Message(
                id=message_id,
                conversation_id=conversation.id,
                user_id=test_user.id,
                role=role,
                content=content,
                status=status,
                created_at=base_time + timedelta(seconds=index),
            )
            for index, (message_id, role, content, status) in enumerate(rows)
        ]
    )
    await db_session.commit()

    history = await ChatService(db_session, test_user)._get_chat_history(conversation.id)

    assert history == [("First question", "First answer"), ("Last question", "Last answer")]


@pytest.mark.asyncio
async def test_non_streaming_turn_sets_title_recency_and_source_filename(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    old_time = utc_now() - timedelta(days=2)
    older_conversation = Conversation(
        id="older-conversation",
        user_id=test_user.id,
        title="Older",
        updated_at=old_time - timedelta(days=1),
    )
    document = _document(test_user.id, "document-1", "guide.pdf")
    db_session.add_all([older_conversation, document])
    await db_session.commit()

    retrieval = _FakeRetrieval(
        sources=[{"document_id": document.id, "text": "Lexora context", "score": 0.9}]
    )
    llm = _FakeLLM(response="Grounded answer")
    _patch_chat_dependencies(monkeypatch, retrieval, llm)
    content = "Explain the document in detail " * 4

    user_message, assistant_message = await ChatService(db_session, test_user).create_message(
        content, document_ids=[document.id]
    )

    conversation = await db_session.get(Conversation, user_message.conversation_id)
    assert conversation.title == content[:50] + "..."
    updated_at = conversation.updated_at.replace(tzinfo=UTC)
    assert updated_at > old_time
    assert user_message.status == "complete"
    assert assistant_message.status == "complete"
    assert assistant_message.error_message is None
    assert assistant_message.content == "Grounded answer"
    assert assistant_message.sources == [
        {
            "document_id": document.id,
            "text": "Lexora context",
            "score": 0.9,
            "filename": "guide.pdf",
        }
    ]
    assert retrieval.calls == [(content, 4, [document.id])]
    llm.generate_async.assert_awaited_once_with(
        query=content,
        context="document context",
        chat_history=[],
    )
    ordered = await ChatService(db_session, test_user).list_conversations()
    assert [item.id for item in ordered] == [conversation.id, older_conversation.id]


@pytest.mark.asyncio
async def test_unfiltered_sources_receive_owned_document_filenames(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    document = _document(test_user.id, "document-unfiltered", "notes.txt")
    db_session.add(document)
    await db_session.commit()
    retrieval = _FakeRetrieval(
        sources=[{"document_id": document.id, "text": "Notes", "score": 0.8}]
    )
    _patch_chat_dependencies(monkeypatch, retrieval, _FakeLLM())

    _, assistant_message = await ChatService(db_session, test_user).create_message("Question")

    assert retrieval.calls == [("Question", 4, None)]
    assert assistant_message.sources[0]["filename"] == "notes.txt"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_ids",
    [
        ["foreign-document"],
        ["pending-document"],
        ["missing-document"],
        ["completed-document", "foreign-document"],
    ],
)
async def test_every_requested_document_is_validated_before_retrieval(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
    requested_ids,
):
    other_user = User(
        id="other-user",
        email="other@example.com",
        password_hash="unused",
        is_active=True,
    )
    db_session.add(other_user)
    db_session.add_all(
        [
            _document(test_user.id, "completed-document", "ready.txt"),
            _document(test_user.id, "pending-document", "pending.txt", status="processing"),
            _document(other_user.id, "foreign-document", "foreign.txt"),
        ]
    )
    await db_session.commit()
    retrieval = _FakeRetrieval()
    llm = _FakeLLM()
    _patch_chat_dependencies(monkeypatch, retrieval, llm)

    with pytest.raises(NotFoundError):
        await ChatService(db_session, test_user).create_message(
            "Question", document_ids=requested_ids
        )

    assert retrieval.calls == []
    llm.generate_async.assert_not_awaited()
    assert await db_session.scalar(select(func.count()).select_from(Conversation)) == 0
    assert await db_session.scalar(select(func.count()).select_from(Message)) == 0


@pytest.mark.asyncio
async def test_conversation_ownership_is_checked_before_retrieval(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    other_user = User(
        id="other-conversation-user",
        email="other-conversation@example.com",
        password_hash="unused",
        is_active=True,
    )
    db_session.add(other_user)
    foreign_conversation = Conversation(
        id="foreign-conversation",
        user_id=other_user.id,
        title="Foreign",
    )
    db_session.add(foreign_conversation)
    await db_session.commit()
    retrieval = _FakeRetrieval()
    _patch_chat_dependencies(monkeypatch, retrieval, _FakeLLM())

    with pytest.raises(NotFoundError):
        await ChatService(db_session, test_user).create_message(
            "Question", conversation_id=foreign_conversation.id
        )

    assert retrieval.calls == []
    assert await db_session.scalar(select(func.count()).select_from(Message)) == 0


@pytest.mark.asyncio
async def test_non_streaming_provider_failure_persists_failed_assistant(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    document = _document(test_user.id, "failure-document", "failure.txt")
    db_session.add(document)
    await db_session.commit()
    retrieval = _FakeRetrieval(
        sources=[{"document_id": document.id, "text": "Context", "score": 0.7}]
    )
    llm = _FakeLLM(error=ServiceUnavailableError("The response service is unavailable"))
    _patch_chat_dependencies(monkeypatch, retrieval, llm)

    with pytest.raises(ServiceUnavailableError):
        await ChatService(db_session, test_user).create_message(
            "Question", document_ids=[document.id]
        )

    messages = (
        (await db_session.execute(select(Message).order_by(Message.created_at))).scalars().all()
    )
    assert [(message.role, message.status) for message in messages] == [
        ("user", "complete"),
        ("assistant", "failed"),
    ]
    assert messages[1].content == ""
    assert messages[1].error_message == "The response service is unavailable"
    assert messages[1].sources[0]["filename"] == "failure.txt"
    conversation = await db_session.get(Conversation, messages[0].conversation_id)
    assert await ChatService(db_session, test_user)._get_chat_history(conversation.id) == []


@pytest.mark.asyncio
async def test_stream_yields_sources_before_chunks_and_persists_complete_message(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    document = _document(test_user.id, "stream-document", "stream.txt")
    db_session.add(document)
    await db_session.commit()
    retrieval = _FakeRetrieval(
        sources=[{"document_id": document.id, "text": "Stream context", "score": 0.6}]
    )
    llm = _FakeLLM(chunks=["Hello", " world"])
    _patch_chat_dependencies(monkeypatch, retrieval, llm)

    events = [
        event
        async for _, event in ChatService(db_session, test_user).create_message_stream(
            "Question", document_ids=[document.id]
        )
    ]

    assert [event["type"] for event in events] == ["sources", "chunk", "chunk"]
    assert events[0]["sources"][0]["filename"] == "stream.txt"
    assert [event["content"] for event in events[1:]] == ["Hello", " world"]
    assistant_message = (
        await db_session.execute(
            select(Message).where(Message.role == "assistant").order_by(Message.created_at)
        )
    ).scalar_one()
    assert assistant_message.content == "Hello world"
    assert assistant_message.status == "complete"
    assert assistant_message.error_message is None


@pytest.mark.asyncio
async def test_stream_disconnect_persists_partial_output_as_interrupted(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    retrieval = _FakeRetrieval(sources=[])
    llm = _FakeLLM(chunks=["partial output"])
    _patch_chat_dependencies(monkeypatch, retrieval, llm)
    stream = ChatService(db_session, test_user).create_message_stream("Question")

    _, sources_event = await anext(stream)
    _, chunk_event = await anext(stream)
    assert sources_event["type"] == "sources"
    assert chunk_event == {"type": "chunk", "content": "partial output"}
    await stream.aclose()

    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.content == "partial output"
    assert assistant_message.status == "interrupted"
    assert assistant_message.error_message == INTERRUPTED_ERROR_MESSAGE
    conversation = await db_session.get(Conversation, assistant_message.conversation_id)
    assert await ChatService(db_session, test_user)._get_chat_history(conversation.id) == []


@pytest.mark.asyncio
async def test_stream_cancellation_persists_partial_output_and_reraises(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    provider_started = asyncio.Event()

    class _BlockingLLM:
        async def generate_stream(self, query, context, chat_history=None):
            yield "partial output"
            provider_started.set()
            await asyncio.Event().wait()

    _patch_chat_dependencies(monkeypatch, _FakeRetrieval(sources=[]), _BlockingLLM())

    async def consume():
        return [
            event
            async for _, event in ChatService(db_session, test_user).create_message_stream(
                "Question"
            )
        ]

    task = asyncio.create_task(consume())
    await provider_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.content == "partial output"
    assert assistant_message.status == "interrupted"
    assert assistant_message.error_message == INTERRUPTED_ERROR_MESSAGE


@pytest.mark.asyncio
async def test_unexpected_provider_failure_persists_safe_failed_message(
    db_session: AsyncSession,
    test_user: User,
    monkeypatch,
):
    llm = _FakeLLM(error=RuntimeError("secret provider payload"))
    _patch_chat_dependencies(monkeypatch, _FakeRetrieval(sources=[]), llm)

    with pytest.raises(RuntimeError):
        await ChatService(db_session, test_user).create_message("Question")

    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.status == "failed"
    assert assistant_message.error_message == RESPONSE_ERROR_MESSAGE
    assert "secret" not in assistant_message.error_message
