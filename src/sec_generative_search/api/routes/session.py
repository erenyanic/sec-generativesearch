"""The EDGAR identity of the signed-in browser's session.

A bridge (D128): the identity is held in memory against the session until step 4
puts it on the job row (D18).  It never enters the ``sessions`` table.  Signing in
and out is in :mod:`sec_generative_search.api.routes.auth`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from sec_generative_search.api.dependencies import (
    get_current_session,
    get_edgar_identity_store,
    require_session,
)
from sec_generative_search.api.errors import http_error
from sec_generative_search.api.schemas import (
    EdgarIdentityClearResponse,
    EdgarIdentityRegisterResponse,
    EdgarIdentityRequest,
)
from sec_generative_search.core.edgar_identity import (
    EdgarIdentity,
    InMemorySessionEdgarIdentityStore,
)
from sec_generative_search.database.sessions import Session

__all__ = ["router"]


router = APIRouter()


@router.post(
    "/session/edgar",
    response_model=EdgarIdentityRegisterResponse,
    tags=["session"],
    summary="Register an EDGAR identity for the active session",
    status_code=201,
)
def register_edgar_identity(
    body: EdgarIdentityRequest,
    session: Session = Depends(require_session),
    edgar_store: InMemorySessionEdgarIdentityStore = Depends(get_edgar_identity_store),
) -> EdgarIdentityRegisterResponse:
    """Bind ``(name, email)`` to the current session.

    The body is validated by Pydantic at the schema boundary and again
    by :class:`EdgarIdentity.from_strings` for shape (control chars,
    syntactically valid email).  Validation errors raise the unified
    400 envelope and never echo the supplied value back.

    Audit-log: emits a single ``edgar_identity_set`` line carrying only
    the session's reference.  Name and email are NEVER logged.
    """
    try:
        identity = EdgarIdentity.from_strings(body.name, body.email)
    except ValueError as exc:
        raise http_error(
            status_code=400,
            error="invalid_edgar_identity",
            message="EDGAR identity failed validation.",
            hint=str(exc),
        ) from exc

    edgar_store.set(session.key, identity, user_id=session.user_id)
    return EdgarIdentityRegisterResponse(registered=True)


@router.delete(
    "/session/edgar",
    response_model=EdgarIdentityClearResponse,
    tags=["session"],
    summary="Clear the active session's EDGAR identity",
)
def clear_edgar_identity(
    session: Session | None = Depends(get_current_session),
    edgar_store: InMemorySessionEdgarIdentityStore = Depends(get_edgar_identity_store),
) -> EdgarIdentityClearResponse:
    """Drop the current session's EDGAR identity; the sign-in stays.

    Idempotent: without a session or an identity it answers ``cleared=False``.
    """
    cleared = session is not None and edgar_store.delete(session.key)
    return EdgarIdentityClearResponse(cleared=cleared)
