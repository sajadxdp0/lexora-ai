"""Celery tasks for durable, owner-scoped document processing."""

import asyncio
import threading

from app.tasks.celery_app import celery_app

_worker_loop: asyncio.AbstractEventLoop | None = None
_worker_loop_lock = threading.Lock()


def _run_async(coroutine):
    """Reuse one worker loop so pooled async OpenAI clients remain valid."""
    global _worker_loop
    with _worker_loop_lock:
        if _worker_loop is None or _worker_loop.is_closed():
            _worker_loop = asyncio.new_event_loop()
        return _worker_loop.run_until_complete(coroutine)


@celery_app.task(
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    acks_late=True,
)
def process_document_task(self, document_id: str, user_id: str):
    """Process an owned document and expose terminal failures to Celery."""
    from sqlalchemy import select

    from app.core.exceptions import NotFoundError
    from app.schemas.database import Document, User, async_session_maker
    from app.services.document_service import get_document_service

    async def _process():
        async with async_session_maker() as db:
            result = await db.execute(
                select(Document).where(
                    Document.id == document_id,
                    Document.user_id == user_id,
                )
            )
            document = result.scalar_one_or_none()
            if document is None:
                raise NotFoundError("Document not found")

            user_result = await db.execute(select(User).where(User.id == user_id))
            user = user_result.scalar_one_or_none()
            if user is None:
                raise NotFoundError("User not found")

            doc_service = get_document_service(db, user)
            await doc_service.process_document(document, propagate_errors=True)
            return {
                "status": document.status,
                "document_id": document_id,
                "error": document.error_message,
            }

    return _run_async(_process())
