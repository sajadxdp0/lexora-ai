"""Document ingestion with bounded uploads and idempotent vector replacement."""

import asyncio
import os
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.exceptions import NotFoundError, ServiceUnavailableError, ValidationError
from app.core.logging import get_logger
from app.schemas.database import Document, User
from app.services.cache_service import get_cache_service
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.vector_service import get_vector_store
from app.utils.document_parser import (
    DocumentParser,
    save_uploaded_file,
    save_uploaded_stream,
    validate_filename,
)
from app.utils.text_chunker import TextChunker

settings = get_settings()
logger = get_logger(__name__)


class DocumentService:
    """Own document uploads, processing, status transitions, and deletion."""

    def __init__(
        self,
        db: AsyncSession,
        user: User,
        chunker: Optional[TextChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        self.db = db
        self.user = user
        self.chunker = chunker or TextChunker(chunk_size=1000, chunk_overlap=200)
        self.embedding_service = embedding_service or get_embedding_service()

    async def upload_document(self, file_content: bytes, filename: str) -> Document:
        """Upload an already-bounded byte payload for compatibility."""
        file_type = self._validate_file(filename)
        if not file_content:
            raise ValidationError("Empty file. Please upload a valid document.")
        if len(file_content) > settings.max_file_size:
            raise ValidationError(
                f"File too large. Maximum size: {settings.max_file_size / 1024 / 1024}MB"
            )

        logger.info("document_upload_started", user_id=self.user.id, filename=filename)
        file_path = await save_uploaded_file(
            file_content,
            filename,
            settings.upload_dir,
            max_size=settings.max_file_size,
        )
        return await self._create_and_dispatch_document(
            file_path=file_path,
            file_size=len(file_content),
            filename=filename,
            file_type=file_type,
        )

    async def upload_document_stream(self, stream: Any, filename: str) -> Document:
        """Stream an upload to disk in bounded chunks and then create its row."""
        file_type = self._validate_file(filename)
        logger.info("document_upload_started", user_id=self.user.id, filename=filename)
        file_path, file_size = await save_uploaded_stream(
            stream,
            filename,
            settings.upload_dir,
            max_size=settings.max_file_size,
        )
        if file_size == 0:
            await asyncio.to_thread(Path.unlink, Path(file_path), missing_ok=True)
            raise ValidationError("Empty file. Please upload a valid document.")

        return await self._create_and_dispatch_document(
            file_path=file_path,
            file_size=file_size,
            filename=filename,
            file_type=file_type,
        )

    async def _create_and_dispatch_document(
        self,
        file_path: str,
        file_size: int,
        filename: str,
        file_type: str,
    ) -> Document:
        document = Document(
            id=str(uuid4()),
            user_id=self.user.id,
            filename=filename,
            file_path=file_path,
            file_type=file_type,
            file_size=file_size,
            status="pending",
        )
        self.db.add(document)
        try:
            await self.db.commit()
            await self.db.refresh(document)
        except BaseException:
            await self.db.rollback()
            await asyncio.to_thread(Path.unlink, Path(file_path), missing_ok=True)
            raise

        if settings.document_processing_mode == "background":
            await self.enqueue_processing(document)
        else:
            await self.process_document(document)

        await self.db.refresh(document)
        return document

    async def enqueue_processing(self, document: Document) -> None:
        """Mark a document queued before publishing its Celery task."""
        if document.user_id != self.user.id:
            raise NotFoundError("Document not found")
        document.status = "queued"
        document.error_message = None
        await self.db.commit()

        try:
            from app.tasks.celery_app import celery_app

            celery_app.send_task(
                "app.tasks.worker.process_document_task",
                args=[document.id, self.user.id],
            )
        except Exception as error:
            document.status = "failed"
            document.error_message = "Failed to enqueue processing task"
            await self.db.commit()
            logger.error(
                "document_processing_enqueue_failed",
                user_id=self.user.id,
                document_id=document.id,
                error_type=type(error).__name__,
            )
            raise ServiceUnavailableError("Document queue is unavailable") from None

    async def process_document(
        self,
        document: Document,
        *,
        propagate_errors: bool = False,
    ) -> None:
        """Lock and process an owned row; completed redeliveries are no-ops."""
        if document.user_id != self.user.id:
            raise NotFoundError("Document not found")

        result = await self.db.execute(
            select(Document)
            .where(Document.id == document.id, Document.user_id == self.user.id)
            .execution_options(populate_existing=True)
            .with_for_update()
        )
        locked_document = result.scalar_one_or_none()
        if locked_document is None:
            raise NotFoundError("Document not found")
        if locked_document.status == "completed":
            return

        locked_document.status = "processing"
        locked_document.error_message = None
        await self.db.commit()

        try:
            await self._process_document(locked_document)
            locked_document.status = "completed"
            logger.info(
                "document_processed",
                user_id=self.user.id,
                document_id=locked_document.id,
                chunks=locked_document.chunk_count,
            )
        except Exception as error:
            locked_document.status = "failed"
            locked_document.error_message = str(error)[:1000] or type(error).__name__
            logger.error(
                "document_processing_failed",
                user_id=self.user.id,
                document_id=locked_document.id,
                error=locked_document.error_message,
            )
            await self.db.commit()
            if propagate_errors:
                raise
            return

        await self.db.commit()

    async def _process_document(self, document: Document) -> None:
        """Parse, chunk, embed, and atomically replace this document's vectors."""
        text = await DocumentParser.parse_async(document.file_path, document.file_type)
        chunks = await asyncio.to_thread(self.chunker.chunk_text, text)
        if not chunks:
            raise ValidationError("No text content found in document")

        vectors = await self.embedding_service.embed_documents_async(chunks)
        vector_store = get_vector_store(self.user.id)
        vector_ids = await vector_store.replace_document_vectors_async(
            document_id=document.id,
            vectors=vectors,
            documents=chunks,
        )
        await self._invalidate_retrieval_cache()

        document.chunk_count = len(chunks)
        document.vector_ids = vector_ids

    async def _invalidate_retrieval_cache(self) -> None:
        """Best-effort invalidation after a committed vector mutation."""
        try:
            cache_service = await get_cache_service()
            await cache_service.flush_pattern(f"retrieval:{self.user.id}:*")
        except Exception as error:
            logger.warning(
                "retrieval_cache_invalidation_failed",
                user_id=self.user.id,
                error=str(error),
            )

    async def get_document(self, document_id: str) -> Document:
        """Get an owned document by ID."""
        result = await self.db.execute(
            select(Document).where(
                Document.id == document_id,
                Document.user_id == self.user.id,
            )
        )
        document = result.scalar_one_or_none()
        if not document:
            raise NotFoundError(f"Document not found: {document_id}")
        return document

    async def list_documents(self, skip: int = 0, limit: int = 20) -> list[Document]:
        """List a bounded page of user documents."""
        if skip < 0 or limit <= 0:
            raise ValidationError("Pagination values are invalid")
        result = await self.db.execute(
            select(Document)
            .where(Document.user_id == self.user.id)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def delete_document(self, document_id: str) -> None:
        """Lock the row, delete vectors first, and never hide vector failures."""
        result = await self.db.execute(
            select(Document)
            .where(Document.id == document_id, Document.user_id == self.user.id)
            .execution_options(populate_existing=True)
            .with_for_update()
        )
        document = result.scalar_one_or_none()
        if document is None:
            raise NotFoundError(f"Document not found: {document_id}")
        if document.status == "processing":
            raise ValidationError("Document is currently being processed")

        vector_store = get_vector_store(self.user.id)
        await vector_store.delete_vectors_async(document_id)
        await self._invalidate_retrieval_cache()

        await self.db.delete(document)
        await self.db.commit()

        try:
            await asyncio.to_thread(os.remove, document.file_path)
        except FileNotFoundError:
            pass
        except OSError as error:
            logger.warning(
                "file_deletion_failed",
                file_path=document.file_path,
                error=str(error),
            )

    def _validate_file(self, filename: str) -> str:
        """Validate the filename and return its canonical advertised type."""
        validate_filename(filename)
        file_type = DocumentParser.get_file_type(filename)
        allowed = {extension.lower().lstrip(".") for extension in settings.allowed_extensions}
        if not file_type or file_type not in allowed:
            raise ValidationError(f"Unsupported file type. Allowed: {', '.join(sorted(allowed))}")
        return file_type


def get_document_service(db: AsyncSession, user: User) -> DocumentService:
    """Factory function to get document service."""
    return DocumentService(db, user)
