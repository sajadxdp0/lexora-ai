"""Document endpoints with bounded streaming uploads."""

from typing import List

from fastapi import APIRouter, File, Query, UploadFile, status

from app.config import get_settings
from app.deps import CurrentUser, DBSession
from app.models.user import DocumentResponse, DocumentStatus, DocumentUploadResponse
from app.schemas.database import Document

settings = get_settings()

router = APIRouter()


@router.post("", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    db: DBSession,
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> DocumentUploadResponse:
    """Stream a PDF, TXT, MD, or DOCX upload for inline or background processing."""
    from app.services.document_service import get_document_service

    try:
        doc_service = get_document_service(db, current_user)
        document = await doc_service.upload_document_stream(file, file.filename or "")
    finally:
        await file.close()

    if settings.document_processing_mode == "background":
        message = "Document uploaded successfully. Processing in background."
    elif document.status == "completed":
        message = "Document uploaded and processed successfully inline."
    else:
        message = "Document uploaded, but inline processing failed."

    return DocumentUploadResponse(
        id=document.id,
        filename=document.filename,
        status=document.status,
        message=message,
        created_at=document.created_at,
    )


@router.get("", response_model=List[DocumentResponse])
async def list_documents(
    db: DBSession,
    current_user: CurrentUser,
    skip: int = Query(default=0, ge=0, le=100_000),
    limit: int = Query(default=20, ge=1, le=100),
) -> List[Document]:
    """List a constrained page of user documents."""
    from app.services.document_service import get_document_service

    doc_service = get_document_service(db, current_user)
    return await doc_service.list_documents(skip=skip, limit=limit)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    db: DBSession,
    current_user: CurrentUser,
) -> Document:
    """Get document details."""
    from app.services.document_service import get_document_service

    return await get_document_service(db, current_user).get_document(document_id)


@router.get("/{document_id}/status", response_model=DocumentStatus)
async def get_document_status(
    document_id: str,
    db: DBSession,
    current_user: CurrentUser,
) -> DocumentStatus:
    """Get document processing status."""
    from app.services.document_service import get_document_service

    document = await get_document_service(db, current_user).get_document(document_id)
    return DocumentStatus(
        id=document.id,
        status=document.status,
        chunk_count=document.chunk_count,
        error_message=document.error_message,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    db: DBSession,
    current_user: CurrentUser,
) -> None:
    """Delete a document and its durable vectors."""
    from app.services.document_service import get_document_service

    await get_document_service(db, current_user).delete_document(document_id)
