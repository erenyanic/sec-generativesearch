"""Access tokens for programs that call the API, for admins (D45; WI-2.5).

- ``POST /api/admin/tokens`` — make a named token with exactly one permission.  The
  answer holds the token; nothing shows it again.
- ``GET /api/admin/tokens`` — every token, with its last use, never its value.
- ``DELETE /api/admin/tokens/{token_id}`` — revoke one.  It stays in the list.

A token opens the routes whose entry in the route policy table names its permission,
and none of these: a machine cannot make, see or revoke tokens.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Path

from sec_generative_search.api.dependencies import (
    admin_route_dependencies,
    get_machine_token_store,
    require_session,
)
from sec_generative_search.api.errors import database_error, http_error
from sec_generative_search.api.schemas import (
    MachineTokenCreateRequest,
    MachineTokenCreateResponse,
    MachineTokenListResponse,
    MachineTokenRevokeResponse,
    MachineTokenSchema,
)
from sec_generative_search.core.exceptions import DatabaseError, TokenNameTakenError
from sec_generative_search.database.machine_tokens import MachineTokenStore
from sec_generative_search.database.sessions import Session

__all__ = ["router"]


router = APIRouter(dependencies=admin_route_dependencies())


@router.post(
    "/tokens",
    response_model=MachineTokenCreateResponse,
    status_code=201,
    summary="Make an access token for a machine",
)
def create_token(
    body: MachineTokenCreateRequest,
    session: Session = Depends(require_session),
    store: MachineTokenStore = Depends(get_machine_token_store),
) -> MachineTokenCreateResponse:
    """Make a token and answer with its value, this once."""
    now = datetime.now(UTC)
    days = body.expires_in_days
    expires_at = None if days is None else now + timedelta(days=days)
    try:
        token = store.create(
            body.name,
            body.permission,
            created_by=session.user_id,
            expires_at=expires_at,
            now=now,
        )
    except TokenNameTakenError:
        raise http_error(
            status_code=409,
            error="token_name_taken",
            message="A token with this name is in force.",
            hint="Choose another name, or revoke that token first.",
        ) from None
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return MachineTokenCreateResponse(
        id=token.id,
        name=body.name,
        permission=body.permission,
        token=token.value,
        created_at=token.created_at,
        expires_at=expires_at,
    )


@router.get(
    "/tokens",
    response_model=MachineTokenListResponse,
    summary="List the access tokens of machines",
)
def list_tokens(
    store: MachineTokenStore = Depends(get_machine_token_store),
) -> MachineTokenListResponse:
    """Every token ever made, newest first, revoked and expired ones included."""
    try:
        records = store.list_all()
    except DatabaseError as exc:
        raise database_error(exc) from exc
    return MachineTokenListResponse(
        tokens=[
            MachineTokenSchema(
                id=record.id,
                name=record.name,
                permission=record.permission,
                created_by=record.created_by,
                created_at=record.created_at,
                last_used_at=record.last_used_at,
                expires_at=record.expires_at,
                revoked_at=record.revoked_at,
            )
            for record in records
        ]
    )


@router.delete(
    "/tokens/{token_id}",
    response_model=MachineTokenRevokeResponse,
    summary="Revoke an access token",
)
def revoke_token(
    token_id: int = Path(..., ge=1),
    session: Session = Depends(require_session),
    store: MachineTokenStore = Depends(get_machine_token_store),
) -> MachineTokenRevokeResponse:
    """Refuse the token from its next request on. No undo; revoking twice is harmless."""
    try:
        found = store.revoke(token_id, revoked_by=session.user_id)
    except DatabaseError as exc:
        raise database_error(exc) from exc
    if not found:
        raise http_error(
            status_code=404,
            error="token_not_found",
            message=f"Token {token_id} does not exist.",
        )
    return MachineTokenRevokeResponse(revoked=True, token_id=token_id)
