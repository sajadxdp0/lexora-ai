"""Regression tests for durable, atomic, process-safe FAISS snapshots."""

import json
import multiprocessing
from pathlib import Path

import faiss
import numpy as np
import pytest

from app.services import vector_service as vector_module
from app.services.vector_service import (
    VectorStore,
    VectorStoreCorruptionError,
)


@pytest.fixture
def vector_directory(tmp_path, monkeypatch):
    directory = tmp_path / "faiss"
    monkeypatch.setattr(vector_module.settings, "faiss_index_path", str(directory))
    return directory


def _replace(store, document_id, text, vector):
    return store.replace_document_vectors(document_id, [vector], [text])


def _metadata_path(store):
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    return store._base_path / manifest["metadata_file"]


def test_snapshot_is_versioned_and_reloaded_by_another_instance(vector_directory):
    first = VectorStore("user-one", dimension=3)
    _replace(first, "document-a", "alpha", [1.0, 0.0, 0.0])

    manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1
    assert manifest["dimension"] == 3
    assert manifest["vector_count"] == 1
    assert (first._base_path / manifest["index_file"]).is_file()
    assert (first._base_path / manifest["metadata_file"]).is_file()
    assert not first.index_path.exists()
    assert not first.metadata_path.exists()

    second = VectorStore("user-one", dimension=3)
    _replace(first, "document-b", "beta", [0.0, 1.0, 0.0])
    results = second.search([0.0, 1.0, 0.0], k=3)
    assert {result["document_id"] for result in results} == {"document-a", "document-b"}


def test_configured_dimension_is_used_by_default(vector_directory, monkeypatch):
    monkeypatch.setattr(vector_module.settings, "openai_embedding_dimensions", 7)
    store = VectorStore("dimension-user")
    assert store.dimension == 7
    assert store.index.d == 7


def test_corrupt_referenced_metadata_fails_closed_for_cached_and_new_stores(
    vector_directory,
):
    store = VectorStore("corrupt-user", dimension=3)
    _replace(store, "document", "trusted", [1.0, 0.0, 0.0])
    metadata_path = _metadata_path(store)
    metadata_path.write_text("[]", encoding="utf-8")

    with pytest.raises(VectorStoreCorruptionError, match="checksum mismatch"):
        store.search([1.0, 0.0, 0.0])
    with pytest.raises(VectorStoreCorruptionError):
        VectorStore("corrupt-user", dimension=3)


def test_corrupt_manifest_fails_closed_instead_of_recreating_index(vector_directory):
    store = VectorStore("manifest-user", dimension=3)
    _replace(store, "document", "trusted", [1.0, 0.0, 0.0])
    store.manifest_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(VectorStoreCorruptionError):
        store.get_stats()
    with pytest.raises(VectorStoreCorruptionError):
        VectorStore("manifest-user", dimension=3)


def test_partial_legacy_snapshot_fails_closed(vector_directory):
    user_directory = vector_directory / "legacy-user"
    user_directory.mkdir(parents=True)
    faiss.write_index(faiss.IndexFlatL2(3), str(user_directory / "index.faiss"))
    with pytest.raises(VectorStoreCorruptionError, match="Incomplete"):
        VectorStore("legacy-user", dimension=3)


def test_legacy_index_and_metadata_remain_readable(vector_directory):
    user_directory = vector_directory / "legacy-user"
    user_directory.mkdir(parents=True)
    index = faiss.IndexFlatL2(3)
    index.add(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
    faiss.write_index(index, str(user_directory / "index.faiss"))
    metadata = [
        {
            "id": "vec_legacy",
            "text": "legacy text",
            "document_id": "legacy-document",
            "embedding": [1.0, 0.0, 0.0],
        }
    ]
    (user_directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    store = VectorStore("legacy-user", dimension=3)
    assert store.search([1.0, 0.0, 0.0])[0]["vector_id"] == "vec_legacy"


def test_redelivery_replaces_chunks_without_duplicates_and_delete_removes_content(
    vector_directory,
):
    api_store = VectorStore("shared-user", dimension=3)
    worker_store = VectorStore("shared-user", dimension=3)
    original_ids = api_store.replace_document_vectors(
        "document",
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ["old chunk one", "old chunk two"],
    )

    replacement_ids = worker_store.replace_document_vectors(
        "document",
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        ["new chunk one", "new chunk two"],
    )
    assert replacement_ids == original_ids
    assert worker_store.get_stats()["total_vectors"] == 2
    results = api_store.search([0.0, 0.0, 1.0], k=10)
    assert len(results) == 2
    assert {result["text"] for result in results} == {"new chunk one", "new chunk two"}

    smaller_ids = api_store.replace_document_vectors("document", [[0.0, 0.0, 1.0]], ["only chunk"])
    assert len(smaller_ids) == 1
    assert worker_store.get_stats()["total_vectors"] == 1

    assert worker_store.delete_vectors("document") is True
    assert api_store.search([0.0, 0.0, 1.0], k=10) == []
    assert VectorStore("shared-user", dimension=3).get_stats()["total_vectors"] == 0


def test_document_filter_is_applied_before_top_k(vector_directory):
    store = VectorStore("filter-user", dimension=3)
    store.replace_document_vectors(
        "blocked-document",
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ["blocked one", "blocked two", "blocked three"],
    )
    _replace(store, "wanted-document", "wanted", [0.9, 0.0, 0.0])

    assert store.search([1.0, 0.0, 0.0], k=1)[0]["document_id"] == "blocked-document"
    filtered = store.search([1.0, 0.0, 0.0], k=1, document_ids=["wanted-document"])
    assert len(filtered) == 1
    assert filtered[0]["document_id"] == "wanted-document"
    assert store.search([1.0, 0.0, 0.0], document_ids=[]) == []


@pytest.mark.parametrize(
    ("vectors", "documents", "document_ids"),
    [
        ([[1.0, 0.0, 0.0]], ["one", "two"], ["document"]),
        ([[1.0, 0.0]], ["one"], ["document"]),
        ([[float("nan"), 0.0, 0.0]], ["one"], ["document"]),
        ([[1e300, 0.0, 0.0]], ["one"], ["document"]),
        ([[1.0, 0.0, 0.0]], [""], ["document"]),
    ],
)
def test_vector_inputs_are_validated(vector_directory, vectors, documents, document_ids):
    store = VectorStore("validation-user", dimension=3)
    with pytest.raises(ValueError):
        store.add_vectors(vectors, documents, document_ids)
    assert store.get_stats()["total_vectors"] == 0


def test_failed_snapshot_publish_preserves_previous_committed_data(vector_directory, monkeypatch):
    store = VectorStore("atomic-user", dimension=3)
    _replace(store, "document", "old", [1.0, 0.0, 0.0])
    previous_manifest = store.manifest_path.read_bytes()
    original_replace = vector_module.os.replace

    def fail_manifest_publish(source, destination):
        if Path(destination) == store.manifest_path:
            raise OSError("simulated manifest publish failure")
        return original_replace(source, destination)

    monkeypatch.setattr(vector_module.os, "replace", fail_manifest_publish)
    with pytest.raises(OSError, match="simulated"):
        _replace(store, "document", "new", [0.0, 1.0, 0.0])

    assert store.manifest_path.read_bytes() == previous_manifest
    assert store.search([1.0, 0.0, 0.0])[0]["text"] == "old"
    assert VectorStore("atomic-user", dimension=3).search([1.0, 0.0, 0.0])[0]["text"] == "old"


def _replace_in_process(base_directory, user_id, document_id, vector, queue):
    try:
        vector_module.settings.faiss_index_path = base_directory
        store = VectorStore(user_id, dimension=3)
        store.replace_document_vectors(document_id, [vector], [document_id])
        queue.put(None)
    except Exception as error:
        queue.put(f"{type(error).__name__}: {error}")


def test_concurrent_process_replacements_publish_a_consistent_snapshot(vector_directory):
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    processes = [
        context.Process(
            target=_replace_in_process,
            args=(
                str(vector_directory),
                "process-user",
                f"document-{index}",
                [float(index + 1), 0.0, 0.0],
                queue,
            ),
        )
        for index in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
        assert not process.is_alive()
        assert process.exitcode == 0

    errors = [queue.get(timeout=2) for _ in processes]
    assert errors == [None, None]
    store = VectorStore("process-user", dimension=3)
    assert store.get_stats()["total_vectors"] == 2
    assert {result["document_id"] for result in store.search([1.0, 0.0, 0.0], k=5)} == {
        "document-0",
        "document-1",
    }
