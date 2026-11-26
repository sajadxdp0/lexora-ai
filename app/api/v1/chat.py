"""Chat endpoints with streaming support."""

import asyncio
import json
from typing import Any, List

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from app.core.exceptions import LexoraException
from app.core.logging import get_logger
from app.deps import CurrentUser, DBSession
from app.models.user import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationResponse,
    MessageResponse,
)
from app.schemas.database import Conversation, Message

logger = get_logger(__name__)

router = APIRouter()
STREAM_ERROR_MESSAGE = "Unable to complete the response. Please try again."


def _sse_event(payload: dict[str, Any]) -> str:
    """Serialize every SSE frame with the same compact JSON format."""
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {data}\n\n"


@router.post("/message", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    db: DBSession,
    current_user: CurrentUser,
) -> ChatResponse:
    """Send a message and get a response (non-streaming)."""
    from app.services.chat_service import get_chat_service

    chat_service = get_chat_service(db, current_user)

    user_message, assistant_message = await chat_service.create_message(
        content=request.message,
        conversation_id=request.conversation_id,
        document_ids=request.document_ids,
    )

    return ChatResponse(
        message=assistant_message.content,
        conversation_id=user_message.conversation_id,
        sources=assistant_message.sources or [],
    )


@router.post("/stream")
async def send_message_stream(
    request: ChatRequest,
    db: DBSession,
    current_user: CurrentUser,
) -> StreamingResponse:
    """Send a message using ordered sources, chunk, and terminal SSE events."""
    from app.services.chat_service import get_chat_service

    chat_service = get_chat_service(db, current_user)

    async def generate():
        conversation_id = request.conversation_id
        sources: list[dict[str, Any]] = []
        message_stream = chat_service.create_message_stream(
            content=request.message,
            conversation_id=request.conversation_id,
            document_ids=request.document_ids,
        )

        try:
            async for user_message, event in message_stream:
                conversation_id = user_message.conversation_id
                if event["type"] == "sources":
                    sources = event["sources"]
                yield _sse_event({**event, "conversation_id": conversation_id})
        except asyncio.CancelledError:
            raise
        except LexoraException as exc:
            yield _sse_event(
                {
                    "type": "error",
                    "message": exc.message,
                    "conversation_id": conversation_id,
                }
            )
            return
        except Exception as exc:
            logger.warning("chat_stream_failed", error_type=type(exc).__name__)
            yield _sse_event(
                {
                    "type": "error",
                    "message": STREAM_ERROR_MESSAGE,
                    "conversation_id": conversation_id,
                }
            )
            return
        finally:
            await message_stream.aclose()

        yield _sse_event(
            {
                "type": "done",
                "conversation_id": conversation_id,
                "sources": sources,
            }
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations", response_model=List[ConversationResponse])
async def list_conversations(
    db: DBSession,
    current_user: CurrentUser,
    skip: int = Query(default=0, ge=0, le=100_000),
    limit: int = Query(default=20, ge=1, le=100),
) -> List[Conversation]:
    """List user's conversations."""
    from app.services.chat_service import get_chat_service

    chat_service = get_chat_service(db, current_user)
    return await chat_service.list_conversations(skip=skip, limit=limit)


@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    request: ConversationCreate,
    db: DBSession,
    current_user: CurrentUser,
) -> Conversation:
    """Create a new conversation."""
    from uuid import uuid4

    conversation = Conversation(
        id=str(uuid4()),
        user_id=current_user.id,
        title=request.title or "New Conversation",
    )
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)

    return conversation


@router.get("/conversations/{conversation_id}", response_model=List[MessageResponse])
async def get_conversation_messages(
    conversation_id: str,
    db: DBSession,
    current_user: CurrentUser,
) -> List[Message]:
    """Get messages in a conversation."""
    from app.services.chat_service import get_chat_service

    chat_service = get_chat_service(db, current_user)
    await chat_service.get_conversation(conversation_id)

    from sqlalchemy import select

    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at)
    )
    return list(result.scalars().all())


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str,
    db: DBSession,
    current_user: CurrentUser,
) -> None:
    """Delete a conversation."""
    from app.services.chat_service import get_chat_service

    chat_service = get_chat_service(db, current_user)
    await chat_service.delete_conversation(conversation_id)
