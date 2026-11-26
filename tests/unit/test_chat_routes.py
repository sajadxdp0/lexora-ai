"""API-visible tests for non-streaming and SSE chat behavior."""

import json
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select

from app.api.v1.chat import send_message_stream
from app.core.exceptions import ServiceUnavailableError
from app.models.user import ChatRequest
from app.schemas.database import Conversation, Document, Message, User
from app.services.chat_service import INTERRUPTED_ERROR_MESSAGE, RESPONSE_ERROR_MESSAGE


class _FakeCache:
    def __init__(self):
        self.values = {}

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value, expire=None):
        self.values[key] = value
        return True


class _FakeRetrieval:
    def __init__(self, sources=None):
        self.sources = sources or []
        self.calls = []

    async def get_context_async(self, query, k=4, document_ids=None):
        self.calls.append((query, k, document_ids))
        return "retrieved context", self.sources


class _FakeLLM:
    def __init__(self, response="Grounded answer", chunks=None, error=None):
        self.generate_async = AsyncMock(return_value=response)
        if error is not None:
            self.generate_async.side_effect = error
        self.chunks = chunks or []
        self.error = error

    async def generate_stream(self, query, context, chat_history=None):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error


def _patch_dependencies(monkeypatch, retrieval, llm):
    from app.services import cache_service as cache_module
    from app.services import llm_service as llm_module
    from app.services import retrieval_service as retrieval_module

    monkeypatch.setattr(cache_module, "get_cache_service", AsyncMock(return_value=_FakeCache()))
    monkeypatch.setattr(retrieval_module, "get_retrieval_service", lambda user_id: retrieval)
    monkeypatch.setattr(llm_module, "get_llm_service", lambda: llm)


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


def _sse_events(response):
    return [
        json.loads(frame[len("data: ") :])
        for frame in response.text.split("\n\n")
        if frame.startswith("data: ")
    ]


@pytest.mark.asyncio
async def test_message_endpoint_returns_citations_and_persists_complete_turn(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    document = _document(test_user.id, "route-document", "route-guide.pdf")
    db_session.add(document)
    await db_session.commit()
    retrieval = _FakeRetrieval(
        sources=[{"document_id": document.id, "text": "Citation", "score": 0.95}]
    )
    llm = _FakeLLM()
    _patch_dependencies(monkeypatch, retrieval, llm)

    response = await client.post(
        "/api/v1/chat/message",
        headers=auth_headers,
        json={"message": "What does the guide say?", "document_ids": [document.id]},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["message"] == "Grounded answer"
    assert payload["sources"][0]["filename"] == "route-guide.pdf"
    llm.generate_async.assert_awaited_once()
    conversation = await db_session.get(Conversation, payload["conversation_id"])
    assert conversation.title == "What does the guide say?"
    messages = (
        (
            await db_session.execute(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.created_at)
            )
        )
        .scalars()
        .all()
    )
    assert [(message.role, message.status) for message in messages] == [
        ("user", "complete"),
        ("assistant", "complete"),
    ]


@pytest.mark.asyncio
async def test_stream_endpoint_orders_sources_chunks_and_done(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    document = _document(test_user.id, "sse-document", "sse-notes.txt")
    db_session.add(document)
    await db_session.commit()
    sources = [{"document_id": document.id, "text": "SSE context", "score": 0.85}]
    retrieval = _FakeRetrieval(sources=sources)
    llm = _FakeLLM(chunks=["First", " second"])
    _patch_dependencies(monkeypatch, retrieval, llm)

    response = await client.post(
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={"message": "Stream this answer", "document_ids": [document.id]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = _sse_events(response)
    assert [event["type"] for event in events] == [
        "sources",
        "chunk",
        "chunk",
        "done",
    ]
    conversation_id = events[0]["conversation_id"]
    assert all(event["conversation_id"] == conversation_id for event in events)
    assert events[0]["sources"][0]["filename"] == "sse-notes.txt"
    assert [event["content"] for event in events[1:3]] == ["First", " second"]
    assert events[-1]["sources"] == events[0]["sources"]
    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.content == "First second"
    assert assistant_message.status == "complete"


@pytest.mark.asyncio
async def test_stream_failure_emits_terminal_safe_error_without_done(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    secret = "secret upstream provider response"
    retrieval = _FakeRetrieval(sources=[])
    llm = _FakeLLM(chunks=["partial answer"], error=RuntimeError(secret))
    _patch_dependencies(monkeypatch, retrieval, llm)

    response = await client.post(
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={"message": "Fail after a chunk"},
    )

    assert response.status_code == 200
    events = _sse_events(response)
    assert [event["type"] for event in events] == ["sources", "chunk", "error"]
    assert events[-1]["message"] == RESPONSE_ERROR_MESSAGE
    assert secret not in response.text
    assert all(event["type"] != "done" for event in events)
    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.content == "partial answer"
    assert assistant_message.status == "failed"
    assert assistant_message.error_message == RESPONSE_ERROR_MESSAGE


@pytest.mark.asyncio
async def test_message_provider_failure_returns_503_and_persists_failed_record(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    llm = _FakeLLM(error=ServiceUnavailableError("The response service is unavailable"))
    _patch_dependencies(monkeypatch, _FakeRetrieval(sources=[]), llm)

    response = await client.post(
        "/api/v1/chat/message",
        headers=auth_headers,
        json={"message": "Provider failure"},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ServiceUnavailableError"
    assert response.json()["error"]["message"] == "The response service is unavailable"
    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.status == "failed"
    assert assistant_message.error_message == "The response service is unavailable"


@pytest.mark.asyncio
async def test_message_rejects_incomplete_document_before_retrieval(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    ready = _document(test_user.id, "ready-document", "ready.txt")
    pending = _document(test_user.id, "pending-document", "pending.txt", status="processing")
    db_session.add_all([ready, pending])
    await db_session.commit()
    retrieval = _FakeRetrieval()
    llm = _FakeLLM()
    _patch_dependencies(monkeypatch, retrieval, llm)

    response = await client.post(
        "/api/v1/chat/message",
        headers=auth_headers,
        json={"message": "Use both documents", "document_ids": [ready.id, pending.id]},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NotFoundError"
    assert retrieval.calls == []
    llm.generate_async.assert_not_awaited()
    assert await db_session.scalar(select(func.count()).select_from(Message)) == 0
    assert await db_session.scalar(select(func.count()).select_from(Conversation)) == 0


@pytest.mark.asyncio
async def test_message_rejects_another_users_conversation(
    client: AsyncClient,
    db_session,
    test_user: User,
    auth_headers,
    monkeypatch,
):
    other_user = User(
        id="route-other-user",
        email="route-other@example.com",
        password_hash="unused",
        is_active=True,
    )
    db_session.add(other_user)
    foreign_conversation = Conversation(
        id="route-foreign-conversation",
        user_id=other_user.id,
        title="Foreign conversation",
    )
    db_session.add(foreign_conversation)
    await db_session.commit()
    retrieval = _FakeRetrieval()
    llm = _FakeLLM()
    _patch_dependencies(monkeypatch, retrieval, llm)

    response = await client.post(
        "/api/v1/chat/message",
        headers=auth_headers,
        json={
            "message": "Private question",
            "conversation_id": foreign_conversation.id,
        },
    )

    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Conversation not found"
    assert retrieval.calls == []
    llm.generate_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_stream_response_disconnect_persists_partial_output(
    db_session,
    test_user: User,
    monkeypatch,
):
    llm = _FakeLLM(chunks=["partial route output"])
    _patch_dependencies(monkeypatch, _FakeRetrieval(sources=[]), llm)

    response = await send_message_stream(
        ChatRequest(message="Disconnect after a chunk"),
        db_session,
        test_user,
    )
    sources_frame = await anext(response.body_iterator)
    chunk_frame = await anext(response.body_iterator)
    assert json.loads(sources_frame[len("data: ") :])["type"] == "sources"
    assert json.loads(chunk_frame[len("data: ") :])["content"] == "partial route output"
    await response.body_iterator.aclose()

    assistant_message = (
        await db_session.execute(select(Message).where(Message.role == "assistant"))
    ).scalar_one()
    assert assistant_message.content == "partial route output"
    assert assistant_message.status == "interrupted"
    assert assistant_message.error_message == INTERRUPTED_ERROR_MESSAGE
