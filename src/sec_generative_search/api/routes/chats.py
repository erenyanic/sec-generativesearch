"""A person's own chat history (D10, D134; WI-2.7).

- ``GET /api/chats`` — one's conversations, the last used first.
- ``GET /api/chats/{conversation_id}`` — its turns, the newest page first.
- ``POST /api/chats/{conversation_id}/turns`` — store a turn.
- ``DELETE /api/chats/{conversation_id}`` — delete one conversation.
- ``DELETE /api/chats?confirm=true`` — delete all of them.

The browser encrypts and decrypts; this module moves blobs it cannot open.  Whose
they are comes from the session, never from the request (rule ID).  Somebody else's
conversation is answered like one that never was.  While the mode is Off nothing new is
stored; what is there can still be read and deleted.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from sec_generative_search.api.dependencies import (
    b64url_encode,
    decode_blob,
    get_chat_history_mode,
    get_chat_store,
    require_session,
    session_required,
)
from sec_generative_search.api.errors import database_error, http_error
from sec_generative_search.api.schemas import (
    ChatConversationResponse,
    ChatConversationSchema,
    ChatDeleteResponse,
    ChatListResponse,
    ChatTurnRequest,
    ChatTurnResponse,
    ChatTurnSchema,
)
from sec_generative_search.core.exceptions import (
    ConversationGoneError,
    DatabaseError,
    SessionEndedError,
)
from sec_generative_search.core.security import ChatHistoryMode
from sec_generative_search.core.vault_formats import is_chat_answer, is_chat_question
from sec_generative_search.database.chats import ChatStore
from sec_generative_search.database.sessions import Session

__all__ = ["router"]


router = APIRouter()

_CONVERSATIONS_PER_PAGE = 50
#: An answer can be half a megabyte, so a page of turns stays small.
_TURNS_PER_PAGE = 20

_Offset = Query(default=0, ge=0, le=1_000_000, description="How many to skip.")


def _conversation_not_found() -> HTTPException:
    return http_error(
        status_code=404,
        error="conversation_not_found",
        message="There is no such conversation. It may have been deleted.",
    )


@router.get("", response_model=ChatListResponse, summary="List one's conversations")
def list_conversations(
    offset: int = _Offset,
    session: Session = Depends(require_session),
    store: ChatStore = Depends(get_chat_store),
    mode: ChatHistoryMode = Depends(get_chat_history_mode),
) -> ChatListResponse:
    """One page of the signed-in person's conversations."""
    try:
        found, total = store.list_conversations(
            session.user_id, limit=_CONVERSATIONS_PER_PAGE, offset=offset
        )
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return ChatListResponse(
        storing=mode is not ChatHistoryMode.OFF,
        conversations=[
            ChatConversationSchema(
                conversation_id=row.conversation_id,
                first_turn_id=row.first_turn_id,
                question=b64url_encode(row.question),
                turns=row.turns,
                last_turn_at=row.last_turn_at,
            )
            for row in found
        ],
        total=total,
    )


@router.get(
    "/{conversation_id}",
    response_model=ChatConversationResponse,
    summary="Read a conversation",
)
def read_conversation(
    conversation_id: UUID,
    offset: int = _Offset,
    session: Session = Depends(require_session),
    store: ChatStore = Depends(get_chat_store),
) -> ChatConversationResponse:
    """The newest turns after skipping *offset*, in the order they were asked."""
    try:
        turns, total = store.read_turns(
            session.user_id, conversation_id, limit=_TURNS_PER_PAGE, offset=offset
        )
    except DatabaseError as exc:
        raise database_error(exc) from exc
    if total == 0:
        raise _conversation_not_found()
    return ChatConversationResponse(
        turns=[
            ChatTurnSchema(
                turn_id=turn.turn_id,
                created_at=turn.created_at,
                question=b64url_encode(turn.question),
                answer=b64url_encode(turn.answer),
            )
            for turn in turns
        ],
        total=total,
    )


@router.post(
    "/{conversation_id}/turns",
    response_model=ChatTurnResponse,
    status_code=201,
    summary="Store a turn",
)
def add_turn(
    conversation_id: UUID,
    body: ChatTurnRequest,
    session: Session = Depends(require_session),
    store: ChatStore = Depends(get_chat_store),
    mode: ChatHistoryMode = Depends(get_chat_history_mode),
) -> ChatTurnResponse:
    """Store a turn the browser encrypted.  Sending it again changes nothing."""
    if mode is ChatHistoryMode.OFF:
        raise http_error(
            status_code=409,
            error="chat_history_off",
            message="Your organisation does not store chats.",
        )
    question = decode_blob(body.question, is_chat_question, field="question")
    answer = decode_blob(body.answer, is_chat_answer, field="answer")
    try:
        store.add_turn(
            session,
            conversation_id,
            body.turn_id,
            question=question,
            answer=answer,
            starts=body.starts,
        )
    except ConversationGoneError:
        raise _conversation_not_found() from None
    except SessionEndedError:
        raise session_required() from None
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return ChatTurnResponse(stored=True)


@router.delete(
    "/{conversation_id}",
    response_model=ChatDeleteResponse,
    summary="Delete a conversation",
)
def delete_conversation(
    conversation_id: UUID,
    session: Session = Depends(require_session),
    store: ChatStore = Depends(get_chat_store),
) -> ChatDeleteResponse:
    """Delete it for good.  Zero turns if there is no such conversation of one's own."""
    try:
        deleted = store.delete_conversation(session.user_id, conversation_id)
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return ChatDeleteResponse(deleted_turns=deleted)


@router.delete("", response_model=ChatDeleteResponse, summary="Delete all one's conversations")
def delete_all(
    confirm: bool = Query(
        default=False,
        description="Must be ``true``, so that a request that lost its conversation's ID "
        "does not delete everything.",
    ),
    session: Session = Depends(require_session),
    store: ChatStore = Depends(get_chat_store),
) -> ChatDeleteResponse:
    """Delete every conversation of the signed-in person, for good."""
    if not confirm:
        raise http_error(
            status_code=400,
            error="confirmation_required",
            message="Deleting all conversations needs confirm=true.",
        )
    try:
        deleted = store.delete_all(session.user_id)
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return ChatDeleteResponse(deleted_turns=deleted)
