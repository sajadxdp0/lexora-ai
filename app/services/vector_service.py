"""Durable, process-safe FAISS storage with atomic per-user snapshots."""

import asyncio
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

SNAPSHOT_FORMAT_VERSION = 1
_USER_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")
_GENERATION_PATTERN = re.compile(r"[a-f0-9]{32}")
_SHA256_PATTERN = re.compile(r"[a-f0-9]{64}")


class VectorStoreCorruptionError(RuntimeError):
    """Raised when persisted vectors cannot be trusted."""


class VectorStore:
    """A per-user FAISS index shared safely by API and worker processes."""

    def __init__(self, user_id: str, dimension: Optional[int] = None):
        if not isinstance(user_id, str) or not _USER_ID_PATTERN.fullmatch(user_id):
            raise ValueError("user_id must be a safe path component")
        self.dimension = settings.openai_embedding_dimensions if dimension is None else dimension
        if (
            not isinstance(self.dimension, int)
            or isinstance(self.dimension, bool)
            or self.dimension <= 0
        ):
            raise ValueError("Vector dimension must be a positive integer")

        self.user_id = user_id
        self._base_path = Path(settings.faiss_index_path) / user_id
        self._base_path.mkdir(parents=True, exist_ok=True)
        self.index_path = self._base_path / "index.faiss"
        self.metadata_path = self._base_path / "metadata.json"
        self.manifest_path = self._base_path / "manifest.json"
        self._lock_path = self._base_path / ".lock"
        self._thread_lock = threading.RLock()
        self.index: Optional[faiss.Index] = None
        self.metadata: list[dict] = []
        self._snapshot_token: Optional[tuple] = None
        self._loaded_persistent_data = False

        with self._locked():
            self._load_or_create_index_locked()

    @contextmanager
    def _locked(self):
        """Serialize threads and processes for this user's snapshot."""
        with self._thread_lock:
            descriptor = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)

    @staticmethod
    def _signature(path: Path) -> Optional[tuple]:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _disk_token_locked(self) -> tuple:
        if self.manifest_path.exists():
            token: list = ["manifest", self._signature(self.manifest_path)]
            try:
                with self.manifest_path.open("r", encoding="utf-8") as file:
                    manifest = json.load(file)
                if isinstance(manifest, dict):
                    generation = manifest.get("generation")
                    if isinstance(generation, str) and _GENERATION_PATTERN.fullmatch(generation):
                        index_path = self._base_path / f"index-{generation}.faiss"
                        metadata_path = self._base_path / f"metadata-{generation}.json"
                        token.extend([self._signature(index_path), self._signature(metadata_path)])
            except (OSError, ValueError, TypeError):
                pass
            return tuple(token)

        index_exists = self.index_path.exists()
        metadata_exists = self.metadata_path.exists()
        if index_exists and metadata_exists:
            return (
                "legacy",
                self._signature(self.index_path),
                self._signature(self.metadata_path),
            )
        if index_exists or metadata_exists:
            return ("corrupt", index_exists, metadata_exists)
        versioned_files = list(self._base_path.glob("index-*.faiss")) + list(
            self._base_path.glob("metadata-*.json")
        )
        return ("orphan",) if versioned_files else ("empty",)

    def _load_or_create_index_locked(self) -> None:
        token = self._disk_token_locked()
        if token[0] == "empty":
            self.index = faiss.IndexFlatL2(self.dimension)
            self.metadata = []
            self._snapshot_token = token
            return
        if token[0] == "corrupt" or token[0] == "orphan":
            raise VectorStoreCorruptionError(f"Incomplete vector snapshot for user {self.user_id}")

        try:
            if token[0] == "manifest":
                index, metadata = self._read_versioned_snapshot()
            else:
                index, metadata = self._read_legacy_snapshot()
            self._validate_snapshot(index, metadata)
        except VectorStoreCorruptionError:
            raise
        except Exception as error:
            raise VectorStoreCorruptionError(
                f"Invalid vector snapshot for user {self.user_id}: {error}"
            ) from None

        self.index = index
        self.metadata = metadata
        self._snapshot_token = token
        self._loaded_persistent_data = True
        logger.info(
            "index_loaded",
            user_id=self.user_id,
            vectors=len(metadata),
            snapshot=token[0],
        )

    def _refresh_from_disk_locked(self) -> None:
        token = self._disk_token_locked()
        if token == self._snapshot_token:
            return
        if self._loaded_persistent_data and token[0] in {"empty", "corrupt", "orphan"}:
            raise VectorStoreCorruptionError(
                f"Persisted vector snapshot for user {self.user_id} disappeared or is incomplete"
            )
        self._load_or_create_index_locked()

    def _read_legacy_snapshot(self) -> tuple[faiss.Index, list[dict]]:
        index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        return index, metadata

    def _read_versioned_snapshot(self) -> tuple[faiss.Index, list[dict]]:
        with self.manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if not isinstance(manifest, dict):
            raise VectorStoreCorruptionError("Vector manifest must be an object")
        if manifest.get("format_version") != SNAPSHOT_FORMAT_VERSION:
            raise VectorStoreCorruptionError("Unsupported vector manifest version")

        generation = manifest.get("generation")
        if not isinstance(generation, str) or not _GENERATION_PATTERN.fullmatch(generation):
            raise VectorStoreCorruptionError("Invalid vector snapshot generation")
        index_name = manifest.get("index_file")
        metadata_name = manifest.get("metadata_file")
        if index_name != f"index-{generation}.faiss":
            raise VectorStoreCorruptionError("Invalid vector index filename")
        if metadata_name != f"metadata-{generation}.json":
            raise VectorStoreCorruptionError("Invalid vector metadata filename")
        if manifest.get("dimension") != self.dimension:
            raise VectorStoreCorruptionError(
                f"Vector dimension mismatch: expected {self.dimension}"
            )
        vector_count = manifest.get("vector_count")
        if type(vector_count) is not int or vector_count < 0:
            raise VectorStoreCorruptionError("Invalid vector count in manifest")

        index_path = self._base_path / index_name
        metadata_path = self._base_path / metadata_name
        for key, path in (
            ("index_sha256", index_path),
            ("metadata_sha256", metadata_path),
        ):
            expected_hash = manifest.get(key)
            if not isinstance(expected_hash, str) or not _SHA256_PATTERN.fullmatch(expected_hash):
                raise VectorStoreCorruptionError(f"Invalid {key} in manifest")
            if self._hash_file(path) != expected_hash:
                raise VectorStoreCorruptionError(f"Vector snapshot checksum mismatch: {key}")

        index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if not isinstance(metadata, list) or len(metadata) != vector_count:
            raise VectorStoreCorruptionError("Vector metadata count does not match manifest")
        return index, metadata

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def _validate_snapshot(self, index: faiss.Index, metadata: list[dict]) -> None:
        if not isinstance(index, faiss.Index) or index.d != self.dimension:
            raise VectorStoreCorruptionError("FAISS index dimension is invalid")
        if not isinstance(metadata, list) or index.ntotal != len(metadata):
            raise VectorStoreCorruptionError("FAISS index and metadata vector counts differ")

        seen_ids: set[str] = set()
        vectors: list[list[float]] = []
        for position, entry in enumerate(metadata):
            if not isinstance(entry, dict):
                raise VectorStoreCorruptionError(f"Invalid metadata entry at position {position}")
            vector_id = entry.get("id")
            document_id = entry.get("document_id")
            text = entry.get("text")
            vector = entry.get("embedding")
            if not isinstance(vector_id, str) or not vector_id or vector_id in seen_ids:
                raise VectorStoreCorruptionError("Vector IDs are invalid or duplicated")
            if not isinstance(document_id, str) or not document_id:
                raise VectorStoreCorruptionError("Vector document ID is invalid")
            if not isinstance(text, str):
                raise VectorStoreCorruptionError("Vector text is invalid")
            if not isinstance(vector, list):
                raise VectorStoreCorruptionError("Vector embedding is invalid")
            self._validate_vector(vector, position)
            seen_ids.add(vector_id)
            vectors.append([float(value) for value in vector])

        if vectors:
            reconstructed = index.reconstruct_n(0, len(vectors))
            expected = np.asarray(vectors, dtype=np.float32)
            if not np.allclose(reconstructed, expected, rtol=1e-6, atol=1e-7):
                raise VectorStoreCorruptionError("FAISS vectors do not match snapshot metadata")

    def _validate_vector(self, vector: list[float], position: int) -> None:
        if not isinstance(vector, list) or len(vector) != self.dimension:
            raise ValueError(f"Vector at position {position} must have dimension {self.dimension}")
        for value in vector:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or not math.isfinite(float(np.float32(value)))
            ):
                raise ValueError(f"Vector at position {position} contains invalid values")

    def _validate_inputs(
        self,
        vectors: list[list[float]],
        documents: list[str],
        document_ids: list[str],
    ) -> np.ndarray:
        if (
            not isinstance(vectors, list)
            or not isinstance(documents, list)
            or not isinstance(document_ids, list)
        ):
            raise ValueError("Vectors, documents, and document_ids must be lists")
        if len(vectors) != len(documents) or len(vectors) != len(document_ids):
            raise ValueError("Vectors, documents, and document_ids must have equal lengths")
        for position, vector in enumerate(vectors):
            self._validate_vector(vector, position)
        for position, (text, document_id) in enumerate(zip(documents, document_ids)):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Document text at position {position} must be non-empty")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError(f"Document ID at position {position} must be non-empty")
        if not vectors:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.asarray(vectors, dtype=np.float32)

    @staticmethod
    def _build_index(vectors: np.ndarray, dimension: int) -> faiss.Index:
        index = faiss.IndexFlatL2(dimension)
        if len(vectors):
            index.add(vectors)
        return index

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _temporary_file(self, prefix: str) -> Path:
        descriptor, name = tempfile.mkstemp(prefix=prefix, dir=self._base_path)
        os.close(descriptor)
        return Path(name)

    def _write_snapshot(self, index: faiss.Index, metadata: list[dict]) -> None:
        """Publish immutable files first and the manifest as the commit point."""
        generation = uuid.uuid4().hex
        index_name = f"index-{generation}.faiss"
        metadata_name = f"metadata-{generation}.json"
        final_index_path = self._base_path / index_name
        final_metadata_path = self._base_path / metadata_name
        temporary_index = self._temporary_file(".index-")
        temporary_metadata = self._temporary_file(".metadata-")
        temporary_manifest = self._temporary_file(".manifest-")
        manifest_published = False

        try:
            faiss.write_index(index, str(temporary_index))
            with temporary_index.open("rb") as file:
                os.fsync(file.fileno())
            with temporary_metadata.open("w", encoding="utf-8") as file:
                json.dump(
                    metadata, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                file.flush()
                os.fsync(file.fileno())

            manifest = {
                "format_version": SNAPSHOT_FORMAT_VERSION,
                "generation": generation,
                "index_file": index_name,
                "metadata_file": metadata_name,
                "dimension": self.dimension,
                "vector_count": len(metadata),
                "index_sha256": self._hash_file(temporary_index),
                "metadata_sha256": self._hash_file(temporary_metadata),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            with temporary_manifest.open("w", encoding="utf-8") as file:
                json.dump(manifest, file, allow_nan=False, separators=(",", ":"))
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_index, final_index_path)
            os.replace(temporary_metadata, final_metadata_path)
            self._fsync_directory(self._base_path)
            os.replace(temporary_manifest, self.manifest_path)
            manifest_published = True
            self._fsync_directory(self._base_path)
        except BaseException:
            paths = [temporary_index, temporary_metadata, temporary_manifest]
            if not manifest_published:
                paths.extend([final_index_path, final_metadata_path])
            for path in paths:
                path.unlink(missing_ok=True)
            raise

        self._cleanup_old_snapshots(generation)

    def _cleanup_old_snapshots(self, current_generation: str) -> None:
        patterns = ("index-*.faiss", "metadata-*.json")
        for pattern in patterns:
            for path in self._base_path.glob(pattern):
                if current_generation in path.name:
                    continue
                try:
                    path.unlink()
                except OSError as error:
                    logger.warning(
                        "vector_snapshot_cleanup_failed", path=str(path), error=str(error)
                    )

    def _commit_local_state(self, index: faiss.Index, metadata: list[dict]) -> None:
        self.index = index
        self.metadata = metadata
        self._snapshot_token = self._disk_token_locked()
        self._loaded_persistent_data = True

    def add_vectors(
        self,
        vectors: list[list[float]],
        documents: list[str],
        document_ids: list[str],
    ) -> list[str]:
        """Atomically append validated vectors and persist a new snapshot."""
        vector_array = self._validate_inputs(vectors, documents, document_ids)
        if not vectors:
            return []

        with self._locked():
            self._refresh_from_disk_locked()
            new_metadata = list(self.metadata)
            vector_ids = [f"vec_{uuid.uuid4().hex}" for _ in vectors]
            for vector_id, vector, text, document_id in zip(
                vector_ids, vector_array, documents, document_ids
            ):
                new_metadata.append(
                    {
                        "id": vector_id,
                        "text": text,
                        "document_id": document_id,
                        "embedding": vector.tolist(),
                    }
                )
            existing_vectors = (
                np.asarray([entry["embedding"] for entry in self.metadata], dtype=np.float32)
                if self.metadata
                else np.empty((0, self.dimension), dtype=np.float32)
            )
            combined = np.concatenate([existing_vectors, vector_array], axis=0)
            new_index = self._build_index(combined, self.dimension)
            self._write_snapshot(new_index, new_metadata)
            self._commit_local_state(new_index, new_metadata)

        logger.info("vectors_added", user_id=self.user_id, count=len(vectors))
        return vector_ids

    def replace_document_vectors(
        self,
        document_id: str,
        vectors: list[list[float]],
        documents: list[str],
    ) -> list[str]:
        """Atomically replace one document's chunks with stable, idempotent IDs."""
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        vector_array = self._validate_inputs(vectors, documents, [document_id] * len(vectors))

        with self._locked():
            self._refresh_from_disk_locked()
            retained = [entry for entry in self.metadata if entry["document_id"] != document_id]
            if not vectors and len(retained) == len(self.metadata):
                return []

            replacements: list[dict] = []
            vector_ids: list[str] = []
            for position, (vector, text) in enumerate(zip(vector_array, documents)):
                identity = hashlib.sha256(
                    f"{self.user_id}:{document_id}:{position}".encode("utf-8")
                ).hexdigest()[:32]
                vector_id = f"vec_{identity}"
                vector_ids.append(vector_id)
                replacements.append(
                    {
                        "id": vector_id,
                        "text": text,
                        "document_id": document_id,
                        "embedding": vector.tolist(),
                    }
                )

            new_metadata = retained + replacements
            if new_metadata:
                vectors_array = np.asarray(
                    [entry["embedding"] for entry in new_metadata], dtype=np.float32
                )
            else:
                vectors_array = np.empty((0, self.dimension), dtype=np.float32)
            new_index = self._build_index(vectors_array, self.dimension)
            self._write_snapshot(new_index, new_metadata)
            self._commit_local_state(new_index, new_metadata)

        logger.info(
            "document_vectors_replaced",
            user_id=self.user_id,
            document_id=document_id,
            count=len(vectors),
        )
        return vector_ids

    def search(
        self,
        query_vector: list[float],
        k: int = 4,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """Search only eligible documents before applying the top-k limit."""
        self._validate_vector(query_vector, 0)
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        if document_ids is not None and (
            not isinstance(document_ids, list)
            or any(not isinstance(document_id, str) for document_id in document_ids)
        ):
            raise ValueError("document_ids must be a list of strings")

        with self._locked():
            self._refresh_from_disk_locked()
            assert self.index is not None
            if self.index.ntotal == 0 or document_ids == []:
                return []

            query = np.asarray([query_vector], dtype=np.float32)
            if document_ids is None:
                candidates = self.metadata
                search_index = self.index
            else:
                allowed = set(document_ids)
                candidate_positions = [
                    position
                    for position, entry in enumerate(self.metadata)
                    if entry["document_id"] in allowed
                ]
                if not candidate_positions:
                    return []
                candidates = [self.metadata[position] for position in candidate_positions]
                candidate_vectors = np.asarray(
                    [entry["embedding"] for entry in candidates], dtype=np.float32
                )
                search_index = self._build_index(candidate_vectors, self.dimension)

            distances, indices = search_index.search(query, min(k, len(candidates)))
            results: list[dict] = []
            for distance, index in zip(distances[0], indices[0]):
                if index < 0 or index >= len(candidates):
                    continue
                entry = candidates[index]
                results.append(
                    {
                        "text": entry["text"],
                        "document_id": entry["document_id"],
                        "vector_id": entry["id"],
                        "score": float(distance),
                    }
                )
            return results

    def delete_vectors(self, document_id: str) -> bool:
        """Atomically delete a document's vectors, returning whether any existed."""
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("document_id must be a non-empty string")
        with self._locked():
            self._refresh_from_disk_locked()
            retained = [entry for entry in self.metadata if entry["document_id"] != document_id]
            if len(retained) == len(self.metadata):
                return False
            if retained:
                vectors = np.asarray([entry["embedding"] for entry in retained], dtype=np.float32)
            else:
                vectors = np.empty((0, self.dimension), dtype=np.float32)
            new_index = self._build_index(vectors, self.dimension)
            self._write_snapshot(new_index, retained)
            self._commit_local_state(new_index, retained)

        logger.info("vectors_deleted", user_id=self.user_id, document_id=document_id)
        return True

    def get_stats(self) -> dict:
        """Return statistics from the latest committed snapshot."""
        with self._locked():
            self._refresh_from_disk_locked()
            return {
                "user_id": self.user_id,
                "dimension": self.dimension,
                "total_vectors": self.index.ntotal if self.index is not None else 0,
                "documents": len({entry["document_id"] for entry in self.metadata}),
            }

    async def replace_document_vectors_async(
        self,
        document_id: str,
        vectors: list[list[float]],
        documents: list[str],
    ) -> list[str]:
        return await asyncio.to_thread(
            self.replace_document_vectors, document_id, vectors, documents
        )

    async def delete_vectors_async(self, document_id: str) -> bool:
        return await asyncio.to_thread(self.delete_vectors, document_id)

    async def search_async(
        self,
        query_vector: list[float],
        k: int = 4,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        return await asyncio.to_thread(self.search, query_vector, k=k, document_ids=document_ids)


class VectorStoreManager:
    """Cache one store per user and process while disk remains authoritative."""

    def __init__(self):
        self._stores: dict[str, VectorStore] = {}
        self._lock = threading.Lock()

    def get_store(self, user_id: str, dimension: Optional[int] = None) -> VectorStore:
        with self._lock:
            store = self._stores.get(user_id)
            if store is None:
                store = VectorStore(user_id, dimension)
                self._stores[user_id] = store
            elif dimension is not None and dimension != store.dimension:
                raise ValueError("Requested vector dimension does not match the user's store")
            return store

    def delete_store(self, user_id: str) -> bool:
        """Remove a cached store without deleting its durable snapshot."""
        with self._lock:
            return self._stores.pop(user_id, None) is not None


vector_store_manager = VectorStoreManager()


def get_vector_store(user_id: str, dimension: Optional[int] = None) -> VectorStore:
    """Return the process-cached store for a user."""
    return vector_store_manager.get_store(user_id, dimension)
