"""Document ingestion lifecycle tests without external providers."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.core.exceptions import ServiceUnavailableError
from app.schemas.database import Document, User
from app.services import document_service as document_module
from app.services.document_service import DocumentService


class FakeEmbeddings:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[list[str]] = []

    async def embed_documents_async(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        if self.error is not None:
            raise self.error
        return [[1.0, 0.0] for _ in texts]


class FakeVectors:
    def __init__(self):
        self.replacements: list[tuple[str, list[list[float]], list[str]]] = []
        self.deletions: list[str] = []

    async def replace_document_vectors_async(self, document_id, vectors, documents):
        self.replacements.append((document_id, vectors, documents))
        return [f"vec-{index}" for index in range(len(vectors))]

    async def delete_vectors_async(self, document_id):
        self.deletions.append(document_id)
        return True


class FakeCache:
    def __init__(self):
        self.flush_pattern = AsyncMock(return_value=1)


def _install_dependencies(monkeypatch, tmp_path: Path, embeddings=None, vectors=None, cache=None):
    embeddings = embeddings or FakeEmbeddings()
    vectors = vectors or FakeVectors()
    cache = cache or FakeCache()
    monkeypatch.setattr(document_module.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(document_module.settings, "document_processing_mode", "inline")
    monkeypatch.setattr(document_module, "get_embedding_service", lambda: embeddings)
    monkeypatch.setattr(document_module, "get_vector_store", lambda _user_id: vectors)

    async def get_cache():
        return cache

    monkeypatch.setattr(document_module, "get_cache_service", get_cache)
    return embeddings, vectors, cache


@pytest.mark.asyncio
@pytest.mark.parametrize(("filename", "expected_type"), [("notes.txt", "txt"), ("notes.md", "md")])
async def test_inline_upload_uses_canonical_types_and_persists_vectors(
    db_session,
    test_user: User,
    tmp_path: Path,
    monkeypatch,
    filename: str,
    expected_type: str,
):
    embeddings, vectors, cache = _install_dependencies(monkeypatch, tmp_path)

    document = await DocumentService(db_session, test_user).upload_document(
        b"Grounded document content", filename
    )

    assert document.status == "completed"
    assert document.file_type == expected_type
    assert document.chunk_count == 1
    assert document.vector_ids == ["vec-0"]
    assert embeddings.calls == [["Grounded document content"]]
    assert vectors.replacements[0][0] == document.id
    cache.flush_pattern.assert_awaited_once_with(f"retrieval:{test_user.id}:*")
    assert Path(document.file_path).is_file()


@pytest.mark.asyncio
async def test_completed_redelivery_is_a_noop(db_session, test_user: User, monkeypatch, tmp_path):
    _install_dependencies(monkeypatch, tmp_path)
    document = Document(
        id="completed-document",
        user_id=test_user.id,
        filename="done.txt",
        file_path=str(tmp_path / "done.txt"),
        file_type="txt",
        file_size=4,
        status="completed",
        chunk_count=1,
    )
    db_session.add(document)
    await db_session.commit()
    service = DocumentService(db_session, test_user)
    service._process_document = AsyncMock(side_effect=AssertionError("must not reprocess"))

    await service.process_document(document)

    service._process_document.assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_provider_failure_marks_document_failed(
    db_session, test_user: User, tmp_path: Path, monkeypatch
):
    _install_dependencies(
        monkeypatch, tmp_path, embeddings=FakeEmbeddings(RuntimeError("provider down"))
    )

    document = await DocumentService(db_session, test_user).upload_document(b"content", "file.txt")

    assert document.status == "failed"
    assert document.error_message == "provider down"
    assert document.chunk_count == 0


@pytest.mark.asyncio
async def test_delete_removes_vectors_file_and_retrieval_cache(
    db_session, test_user: User, tmp_path: Path, monkeypatch
):
    _, vectors, cache = _install_dependencies(monkeypatch, tmp_path)
    file_path = tmp_path / "delete.txt"
    file_path.write_text("delete me", encoding="utf-8")
    document = Document(
        id="delete-document",
        user_id=test_user.id,
        filename="delete.txt",
        file_path=str(file_path),
        file_type="txt",
        file_size=9,
        status="completed",
        chunk_count=1,
    )
    db_session.add(document)
    await db_session.commit()

    await DocumentService(db_session, test_user).delete_document(document.id)

    assert vectors.deletions == [document.id]
    cache.flush_pattern.assert_awaited_once_with(f"retrieval:{test_user.id}:*")
    assert not file_path.exists()
    result = await db_session.execute(select(Document).where(Document.id == document.id))
    assert result.scalar_one_or_none() is None


@pytest.mark.asyncio
async def test_queue_failure_is_safe_and_observable(
    db_session, test_user: User, tmp_path: Path, monkeypatch
):
    _install_dependencies(monkeypatch, tmp_path)
    monkeypatch.setattr(document_module.settings, "document_processing_mode", "background")

    from app.tasks.celery_app import celery_app

    def fail_send(*_args, **_kwargs):
        raise RuntimeError("redis://:secret-broker-password@broker/1")

    monkeypatch.setattr(celery_app, "send_task", fail_send)
    service = DocumentService(db_session, test_user)

    with pytest.raises(ServiceUnavailableError, match="queue is unavailable"):
        await service.upload_document(b"content", "queued.txt")

    result = await db_session.execute(select(Document).where(Document.user_id == test_user.id))
    document = result.scalar_one()
    assert document.status == "failed"
    assert document.error_message == "Failed to enqueue processing task"
    assert "secret-broker-password" not in document.error_message
