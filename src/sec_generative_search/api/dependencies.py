"""FastAPI dependency providers.

All dependencies read pre-initialised singletons from
``request.app.state`` (set during the lifespan startup in
:mod:`sec_generative_search.api.app`). This keeps the API on a single
ChromaDB connection, one PostgreSQL pool, and a single embedding
model across the process.

Security contract:

        - ``API_KEY`` and ``API_ADMIN_KEY`` comparisons go through
            :func:`~sec_generative_search.core.security.secure_compare` —
            never ``==``, never a bare ``hmac.compare_digest`` (which raises
            ``TypeError`` on a non-ASCII ``str``: a 500 instead of a 401).
        - Every route's role comes from the route policy table and is enforced
            by one dependency on the whole app (:func:`enforce_route_role`).
        - A machine's access token (D45) opens only a route whose policy entry
            names its permission; every other route ignores it.
        - The session cookie is worth only what the ``sessions`` table says of
            it (``api.limits.SessionLookupMiddleware``); its raw value goes to the session
            store and back into the cookie, never into a log line.
        - ``X-Provider-Key-{provider}`` header values are parsed into a
            per-request map and consulted as the outermost tier of the
            resolver chain. The header-name suffix is shape-checked against
            the lower-case slug pattern; anything else is dropped so a
            malformed header cannot key a credential lookup. Headers are
            already redacted at the access-log layer
            (:data:`api.access_log.REDACTED_HEADER_PREFIXES`).
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from fastapi import Depends, HTTPException, Request, Response, Security
from fastapi.params import Depends as DependsParam
from fastapi.security import APIKeyHeader
from starlette.requests import HTTPConnection

from sec_generative_search.api.errors import http_error
from sec_generative_search.api.policies import RouteRole, resolve_policy
from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.credentials import (
    ApiKeyResolver,
    CredentialStore,
    chain_resolvers,
    encrypted_user_resolver,
)
from sec_generative_search.core.edgar_identity import (
    EdgarIdentity,
    InMemorySessionEdgarIdentityStore,
    validate_edgar_email,
    validate_edgar_name,
)
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import (
    ChatHistoryMode,
    TokenPermission,
    mask_secret,
    secure_compare,
)
from sec_generative_search.database.machine_tokens import MachineToken, MachineTokenStore
from sec_generative_search.database.sessions import Session, SessionStore
from sec_generative_search.providers.factory import default_api_key_resolver

if TYPE_CHECKING:
    from sec_generative_search.api.tasks import TaskManager
    from sec_generative_search.core.vault_formats import RecoveryPublicKey
    from sec_generative_search.database import (
        ChromaDBClient,
        FilingStore,
        MetadataRegistry,
    )
    from sec_generative_search.database.chats import ChatStore
    from sec_generative_search.database.rate_counters import RateCounterStore
    from sec_generative_search.database.users import UserStore
    from sec_generative_search.providers.base import BaseEmbeddingProvider
    from sec_generative_search.search import RetrievalService

__all__ = [
    "ADMIN_USER_ID",
    "EDGAR_EMAIL_HEADER",
    "EDGAR_NAME_HEADER",
    "PROVIDER_KEY_HEADER_PREFIX",
    "SESSION_COOKIE_NAME",
    "SESSION_SCOPE_KEY",
    "TOKEN_SCOPE_KEY",
    "admin_route_dependencies",
    "clear_session_cookie",
    "client_ip",
    "enforce_route_role",
    "extract_edgar_headers",
    "get_chroma",
    "get_current_session",
    "get_edgar_identity",
    "get_edgar_identity_store",
    "get_embedder",
    "get_encrypted_credential_store",
    "get_filing_store",
    "get_machine_token_store",
    "get_rate_counters",
    "get_recovery_public_key",
    "get_registry",
    "get_retrieval_service",
    "get_session_store",
    "get_task_manager",
    "get_user_store",
    "header_resolver",
    "is_admin_request",
    "may_reach_task",
    "parse_provider_key_headers",
    "read_bearer_token",
    "read_session_cookie",
    "request_scoped_resolver",
    "require_session",
    "require_session_store",
    "require_user_store",
    "session_required",
    "set_session_cookie",
    "verify_admin_key",
    "verify_api_key",
]


logger = get_logger(__name__)


# The session cookie's name.  Defined here and nowhere else: the frontend passes
# the cookie on without knowing it.
SESSION_COOKIE_NAME = "sec_rag_session"

# Browsers keep a cookie for at most 400 days, whatever the server asks for.  This
# is what "no time limit" (D130) can mean for one: sign in again after that.
_COOKIE_MAX_AGE_SECONDS = 400 * 24 * 60 * 60


# ---------------------------------------------------------------------------
# Shared route helpers (F33) — one copy each, so the session-cookie
# attributes, the audit-line client IP and the user-tier 503 cannot drift
# between the routers that use them.
# ---------------------------------------------------------------------------


def set_session_cookie(response: Response, raw_id: str, *, ends_at: datetime | None = None) -> None:
    """Hand the browser its session ID, with unconditional security attributes.

    ``Secure`` and ``HttpOnly`` are unconditional.  ``SameSite=Strict``
    is the strongest mode there is: another site's page cannot make a
    browser send the cookie.  The one place the cookie is set; never
    re-fork it.

    A page load sets it again, so the browser's 400 days start anew.  *ends_at* is
    the session's absolute end, if it has one: the cookie never promises more.
    """
    max_age = _COOKIE_MAX_AGE_SECONDS
    if ends_at is not None:
        left = int((ends_at - datetime.now(UTC)).total_seconds())
        max_age = min(max(left, 1), max_age)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_id,
        max_age=max_age,
        path="/",
        httponly=True,
        secure=True,
        samesite="strict",
    )


def clear_session_cookie(response: Response) -> None:
    """Issue an immediate-expiry ``Set-Cookie`` mirroring :func:`set_session_cookie`.

    ``delete_cookie`` needs the path (and, for browsers to match, the same
    attributes) the cookie was set with.
    """
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        secure=True,
        httponly=True,
        samesite="strict",
    )


def client_ip(connection: HTTPConnection) -> str:
    """Best-effort peer address for audit-log lines (HTTP or WebSocket).

    ``connection.client`` is ``None`` for ASGI scopes lacking a peer
    address (older test clients, certain proxies); ``"unknown"`` keeps the
    audit-line shape stable.  It is ``scope["client"]`` — the value
    uvicorn's ``ProxyHeadersMiddleware`` sets from a *trusted*
    ``X-Forwarded-For`` only (D42), the same address the rate limits
    count.
    """
    return connection.client.host if connection.client else "unknown"


def b64url_encode(value: bytes) -> str:
    """Bytes as every binary field travels: base64url without padding."""
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


#: HKDF-SHA256 output width: what a browser proves a password with.
AUTH_PROOF_BYTES = 32


def b64url_decode_fixed(value: str, expected_len: int, *, field: str) -> bytes:
    """Decode a base64url string and reject any unexpected length.

    The wire-side Pydantic pattern already locks the encoded length;
    this defends against an attacker who crafts a base64-valid string
    that decodes to the wrong byte width — Pydantic's length bounds
    are over the encoded text, not the decoded bytes.
    """
    padding = (-len(value)) % 4
    try:
        decoded = base64.urlsafe_b64decode(value + ("=" * padding))
    except (ValueError, TypeError) as exc:
        raise http_error(
            status_code=400,
            error="invalid_payload",
            message=f"{field} is not a valid base64url string.",
        ) from exc
    if len(decoded) != expected_len:
        raise http_error(
            status_code=400,
            error="invalid_payload",
            message=f"{field} decodes to {len(decoded)} bytes; expected {expected_len}.",
        )
    return decoded


def decode_blob(value: str, is_known: Callable[[bytes], bool], *, field: str) -> bytes:
    """Decode an encrypted blob and refuse one in a format the product does not know."""
    padding = (-len(value)) % 4
    try:
        decoded = base64.urlsafe_b64decode(value + ("=" * padding))
    except (ValueError, TypeError) as exc:
        raise http_error(
            status_code=400,
            error="invalid_payload",
            message=f"{field} is not a valid base64url string.",
        ) from exc
    if not is_known(decoded):
        raise http_error(
            status_code=400,
            error="invalid_payload",
            message=f"{field} is too large or not in a known format.",
        )
    return decoded


def require_user_store(store: UserStore | None) -> UserStore:
    """Refuse user-tier routes when the user tier is disabled.

    A deployment whose users are enrolled but whose pepper is unset has
    ``None`` on ``app.state.user_store``; surface a 503 so the SPA shows a coherent
    "feature not available" message rather than a 500 trace.
    """
    if store is None:
        raise http_error(
            status_code=503,
            error="user_tier_disabled",
            message="User-tier authentication is not available on this deployment.",
            hint="Configure the auth pepper (API_AUTH_PEPPER) and restart the API.",
        )
    return store


# The name the installation's own LLM keys are stored under. They belong to the
# organisation, not to a person: the ``sec-rag provider`` commands on the server
# manage them, and only an admin's requests use them.
ADMIN_USER_ID = "__admin__"


# ---------------------------------------------------------------------------
# API key authentication
# ---------------------------------------------------------------------------


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_admin_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)


def _secrets_match(provided: str | None, expected: str) -> bool:
    """Constant-time secret comparison.  ``None`` always returns False.

    :func:`secure_compare` compares UTF-8 bytes, so a non-ASCII header value
    is a plain mismatch (``401`` + the denial audit line) — a bare
    ``hmac.compare_digest`` on ``str`` raised ``TypeError`` there, which
    surfaced as an unaudited ``500``.
    """
    return secure_compare(provided, expected)


async def verify_api_key(
    request: Request,
    api_key: str | None = Security(_api_key_header),
) -> None:
    """Validate the ``X-API-Key`` header when authentication is enabled.

    When ``API_KEY`` is unset (Scenario A — local dev) authentication is
    disabled and every caller passes through.  When it is set, the
    header MUST match (constant-time comparison) or the request is
    rejected with 401.

    Denials emit a ``SECURITY_AUDIT:`` line carrying the client IP and
    endpoint so unauthorised probing is greppable in operator logs. The
    key value itself is never logged.
    """
    _check_api_key(request, api_key)


def _check_api_key(request: HTTPConnection, api_key: str | None) -> None:
    expected = get_settings().api.key
    # A machine has its token instead of the shared keys; the gate checked it.
    if expected is None or _token_of(request) is not None:
        return
    if not _secrets_match(api_key, expected):
        peer = client_ip(request)
        audit_log(
            "api_key_denied",
            detail=(f"client_ip={peer} endpoint={request.scope['method']} {request.url.path}"),
        )
        raise http_error(
            status_code=401,
            error="unauthorised",
            message="Invalid or missing API key.",
            hint="Provide a valid key via the X-API-Key header.",
        )


async def verify_admin_key(
    request: Request,
    admin_key: str | None = Security(_admin_key_header),
) -> None:
    """Validate the ``X-Admin-Key`` header for destructive operations.

    Two-tier access control:

    - ``API_ADMIN_KEY`` unset → unrestricted (Scenario A).
    - ``API_ADMIN_KEY`` set → caller MUST supply a matching
      ``X-Admin-Key`` header; mismatches log an audit-log entry and
      return 403.

    Wire this with ``Depends(verify_admin_key)`` on routes that mutate
    or destroy filings, drop credentials, or unload provider caches.
    """
    expected = get_settings().api.admin_key
    if expected is None or _token_of(request) is not None:
        return
    if not _secrets_match(admin_key, expected):
        peer = client_ip(request)
        audit_log(
            "admin_denied",
            detail=(f"client_ip={peer} endpoint={request.method} {request.url.path}"),
        )
        raise http_error(
            status_code=403,
            error="admin_required",
            message="Admin access is required for this operation.",
            hint="Provide a valid admin key via the X-Admin-Key header.",
        )


def is_admin_request(request: Request) -> bool:
    """Return whether an admin is asking: the account's role, never a header alone.

    This does *not* raise — used by the status endpoint to surface
    ``is_admin`` without blocking non-admin callers, and by the resolver
    factory to gate the installation's stored keys.  While ``API_ADMIN_KEY``
    exists (until WI-2.9) a configured one must match as well.
    """
    session = _session_of(request)
    if session is None or not session.is_admin:
        return False
    expected = get_settings().api.admin_key
    if expected is None:
        return True
    return _secrets_match(request.headers.get("X-Admin-Key"), expected)


def admin_route_dependencies() -> list[DependsParam]:
    """Canonical dependency list for routes that mutate or destroy state.

    A destructive route must present both headers. Wiring both
    dependencies on the route - rather than only ``verify_admin_key`` -
    keeps the read tier load-bearing: when ``API_KEY`` is configured but
    ``API_ADMIN_KEY`` is not, a non-admin caller still cannot reach the
    destructive route because the read check rejects first; when both
    are unset, every caller passes through.

    Usage::

        router = APIRouter(dependencies=admin_route_dependencies())
        # or per-route: ``@router.delete("/x", dependencies=admin_route_dependencies())``

    Returned as a fresh list on each call so a router that mutates the
    list (FastAPI does not, but downstream code might) cannot poison the
    canonical wiring for other routers.
    """
    return [Depends(verify_api_key), Depends(verify_admin_key)]


# ---------------------------------------------------------------------------
# Singleton state providers
# ---------------------------------------------------------------------------


def get_registry(request: Request) -> MetadataRegistry:
    return request.app.state.registry


def get_chroma(request: Request) -> ChromaDBClient:
    return request.app.state.chroma


def get_filing_store(request: Request) -> FilingStore:
    return request.app.state.filing_store


def get_embedder(request: Request) -> BaseEmbeddingProvider:
    return request.app.state.embedder


def get_retrieval_service(request: Request) -> RetrievalService:
    return request.app.state.retrieval_service


def get_session_store(request: Request) -> SessionStore | None:
    """The PostgreSQL session store, or ``None`` in an app built without one."""
    return getattr(request.app.state, "session_store", None)


def require_session_store(request: Request) -> SessionStore:
    """The session store, or the same ``503`` as a missing user tier."""
    store = get_session_store(request)
    if store is None:
        raise http_error(
            status_code=503,
            error="user_tier_disabled",
            message="User-tier authentication is not available on this deployment.",
        )
    return store


def read_session_cookie(connection: HTTPConnection) -> str | None:
    """The raw cookie value (HTTP or WebSocket).  For the session store only."""
    return connection.cookies.get(SESSION_COOKIE_NAME) or None


# Where a request keeps the answer to "who is signed in".  Written by
# ``SessionLookupMiddleware`` alone, once per request; never kept past it.
SESSION_SCOPE_KEY = "sec_generative_search.session"


def _session_of(connection: HTTPConnection) -> Session | None:
    """Who is signed in, or ``None``, as the session lookup found it.

    A ``KeyError`` on an anonymous route: nobody looked there, and "nobody is
    signed in" would be a guess.
    """
    session: Session | None = connection.scope[SESSION_SCOPE_KEY]
    return session


# Where a request keeps the machine token it came with, when the token is in force
# and the route takes one.  Written by ``SessionLookupMiddleware`` alone.
TOKEN_SCOPE_KEY = "sec_generative_search.machine_token"


def read_bearer_token(connection: HTTPConnection) -> str | None:
    """The value after ``Authorization: Bearer``, or ``None`` without that header.

    An empty value is still a token, one that is never valid.  Another scheme is
    not ours: a proxy in front may use it.
    """
    scheme, _, value = connection.headers.get("Authorization", "").partition(" ")
    return value.strip() if scheme.lower() == "bearer" else None


def _token_of(connection: HTTPConnection) -> MachineToken | None:
    """The machine token this request came with, if its route takes one."""
    token: MachineToken | None = connection.scope.get(TOKEN_SCOPE_KEY)
    return token


async def get_current_session(request: Request) -> Session | None:
    """Who is signed in, or ``None``.  For routes that need an account.

    ``async`` because it waits for nothing: the lookup is done, so it takes no
    thread from the pool that runs the routes.
    """
    return _session_of(request)


def session_required() -> HTTPException:
    """The answer to a request without a live session."""
    return http_error(
        status_code=401,
        error="session_required",
        message="No active session.",
        hint="Sign in again.",
    )


async def require_session(
    session: Session | None = Depends(get_current_session),
) -> Session:
    """The live session, or ``401 session_required``."""
    if session is None:
        raise session_required()
    return session


def _check_machine_token(request: Request, permission: TokenPermission) -> None:
    """Refuse a token that is not in force, or that has another permission.

    The answer does not say whether a refused token was ever valid.
    """
    token = _token_of(request)
    if token is not None and token.permission is permission:
        return
    audit_log(
        "machine_token_denied",
        detail=(
            f"token_id={'none' if token is None else token.id} client_ip={client_ip(request)} "
            f"endpoint={request.method} {request.url.path}"
        ),
    )
    if token is None:
        raise http_error(
            status_code=401,
            error="invalid_token",
            message="The access token is not valid.",
            hint="It may have expired or been revoked. Ask an administrator for a new one.",
            headers={"WWW-Authenticate": 'Bearer error="invalid_token"'},
        )
    raise http_error(
        status_code=403,
        error="permission_required",
        message="The access token does not have the permission this needs.",
        hint="Ask an administrator for a token with the right permission.",
    )


async def enforce_route_role(connection: HTTPConnection) -> None:
    """Refuse a caller without the role the route policy table asks for (rule A).

    A dependency of the whole app (``create_app``), so no route can be left
    out: one missing from the table is admin only.  The account's role is read
    from PostgreSQL on every request, together with its session, so a demotion
    counts from the next request on.

    On a route whose entry names a permission, a request that carries a bearer token
    is a machine's (D45): the token alone decides, and a cookie sent along counts for
    nothing.  Everywhere else the token is ignored, so it is worth no more than no
    credential.

    Until WI-2.9 the shared ``API_KEY`` is checked first for an account, and
    :func:`admin_route_dependencies` still asks for the admin key after this.

    A WebSocket passes: this runs before its route, which must check the origin
    before anything else and asks for the session itself.
    """
    if connection.scope["type"] != "http":
        return
    request = cast(Request, connection)
    policy = resolve_policy(request.scope["path"], request.method)
    role = policy.role
    if role is RouteRole.ANONYMOUS:
        return
    if policy.permission is not None and read_bearer_token(request) is not None:
        _check_machine_token(request, policy.permission)
        return
    _check_api_key(request, request.headers.get("X-API-Key"))
    session = _session_of(request)
    if session is None:
        raise session_required()
    if role is RouteRole.ADMIN and not session.is_admin:
        audit_log(
            "admin_role_denied",
            detail=(
                f"user_id={session.user_id} session={session.reference} "
                f"client_ip={client_ip(request)} "
                f"endpoint={request.method} {request.url.path}"
            ),
        )
        raise http_error(
            status_code=403,
            error="admin_required",
            message="Admin access is required for this operation.",
            hint="Ask an administrator.",
        )


def may_reach_task(session: Session, owner_id: int | None) -> bool:
    """Whether this account may see and cancel an ingest task: its own, or any
    one for an admin (D3).  A task without a recorded owner is for admins only.
    """
    return session.is_admin or owner_id == session.user_id


def get_encrypted_credential_store(request: Request) -> CredentialStore | None:
    """Return the encrypted store when configured; ``None`` otherwise.

    The encrypted tier is a profile-driven optional dependency
    (``DB_PERSIST_PROVIDER_CREDENTIALS``); the resolver factory must
    treat its absence as a no-op rather than a hard error.
    """
    return getattr(request.app.state, "encrypted_credential_store", None)


def get_edgar_identity_store(request: Request) -> InMemorySessionEdgarIdentityStore:
    """Return the in-memory per-session EDGAR identity store."""
    return request.app.state.edgar_identity_store


def get_task_manager(request: Request) -> TaskManager:
    """Return the lifespan-managed background ingestion task manager."""
    return request.app.state.task_manager


def get_user_store(request: Request):
    """Return the user store, or ``None`` when not configured.

    The user store refuses to start when users are enrolled but the
    pepper is unset; such a deployment sees ``None`` here. The auth route handlers refuse
    with a 503 ``user_tier_disabled`` envelope when this is ``None``.
    """
    return getattr(request.app.state, "user_store", None)


def get_machine_token_store(request: Request) -> MachineTokenStore:
    """The store of machines' access tokens."""
    return request.app.state.machine_tokens


def get_recovery_public_key(request: Request) -> RecoveryPublicKey | None:
    """The key an extra copy of each data key is locked with, or ``None``.

    ``None`` unless the organisation-recoverable mode is on.
    """
    if get_chat_history_mode(request) is not ChatHistoryMode.ORGANISATION_RECOVERABLE:
        return None
    key: RecoveryPublicKey | None = getattr(request.app.state, "recovery_public_key", None)
    return key


def get_chat_history_mode(request: Request) -> ChatHistoryMode:
    """What the installation keeps of chats: the default until an admin can choose (D134)."""
    mode: ChatHistoryMode = getattr(request.app.state, "chat_history_mode", ChatHistoryMode.PRIVATE)
    return mode


def get_chat_store(request: Request) -> ChatStore:
    """The store of everybody's encrypted chat turns."""
    return request.app.state.chat_store


def get_rate_counters(request: Request) -> RateCounterStore:
    """The rate-limit counters. No fallback: without them nothing may pass uncounted."""
    return request.app.state.rate_counters


# ---------------------------------------------------------------------------
# Per-request EDGAR identity header parsing + resolver
# ---------------------------------------------------------------------------


# The two headers a multi-tenant deployment uses to carry the *acting*
# user's EDGAR identity.  Both are fully suppressed at the access-log
# layer (see ``api.access_log.SUPPRESSED_HEADER_NAMES``) — neither value
# may ever appear in any log record at any verbosity level.
EDGAR_NAME_HEADER = "X-Edgar-Name"
EDGAR_EMAIL_HEADER = "X-Edgar-Email"


def extract_edgar_headers(request: Request) -> EdgarIdentity | None:
    """Parse and validate ``X-Edgar-Name`` / ``X-Edgar-Email``.

    Returns the validated identity when *both* headers are present and
    pass shape validation.  Returns ``None`` when either header is
    absent — partial input is treated as no input so the resolver chain
    can fall through to the next tier.

    Validation failures raise a structured 400 envelope.  The error
    message NEVER echoes the supplied value (header content might be PII
    or attacker-controlled and we treat both identically); the caller
    only learns *which* field failed.
    """
    name_raw = request.headers.get(EDGAR_NAME_HEADER)
    email_raw = request.headers.get(EDGAR_EMAIL_HEADER)
    if name_raw is None or email_raw is None:
        return None

    try:
        name = validate_edgar_name(name_raw)
    except ValueError as exc:
        raise http_error(
            status_code=400,
            error="invalid_edgar_identity",
            message=f"{EDGAR_NAME_HEADER} header is invalid.",
            hint=str(exc),
        ) from exc
    try:
        email = validate_edgar_email(email_raw)
    except ValueError as exc:
        raise http_error(
            status_code=400,
            error="invalid_edgar_identity",
            message=f"{EDGAR_EMAIL_HEADER} header is invalid.",
            hint=str(exc),
        ) from exc

    return EdgarIdentity(name=name, email=email)


def get_edgar_identity(
    request: Request,
    session: Session | None = Depends(get_current_session),
    store: InMemorySessionEdgarIdentityStore = Depends(get_edgar_identity_store),
) -> EdgarIdentity:
    """Resolve the EDGAR identity for the current request.

    Resolver chain (first hit wins):

    1. **Headers** (``X-Edgar-Name`` + ``X-Edgar-Email``) — short-lived,
       per-request override.  Both headers must be present together;
       a partial pair falls through to the next tier.
    2. **Session store** keyed by the live session, when an identity was
       registered via ``POST /api/session/edgar``.
    3. **Admin-env fallback** — :envvar:`EDGAR_IDENTITY_NAME` +
       :envvar:`EDGAR_IDENTITY_EMAIL` — only consulted when
       :envvar:`API_EDGAR_SESSION_REQUIRED` is ``false`` (Scenario A).

    Errors:

        - ``API_EDGAR_SESSION_REQUIRED=true`` and no header / session
          identity → 401 ``edgar_identity_required``.
        - ``API_EDGAR_SESSION_REQUIRED=false`` and no admin-env fallback
          configured either → 503 ``edgar_identity_unavailable``.

    Audit-log: emits a single ``edgar_identity_resolved`` line carrying
    the resolver tier name and the session's reference when the
    session tier hits.  Name and email values are never logged.
    """
    settings = get_settings()
    session_required = settings.api.edgar_session_required

    # Tier 1 — per-request headers.
    header_identity = extract_edgar_headers(request)
    if header_identity is not None:
        audit_log("edgar_identity_resolved", detail="resolver=header")
        return header_identity

    # Tier 2 — session store.
    if session is not None:
        stored = store.get(session.key)
        if stored is not None:
            audit_log(
                "edgar_identity_resolved",
                detail=f"resolver=session session={session.reference}",
            )
            return stored

    # Tier 3 — admin-env fallback (Scenario A only).
    if session_required:
        raise http_error(
            status_code=401,
            error="edgar_identity_required",
            message=("Per-session EDGAR identity is required for this deployment."),
            hint=(
                "Register one via POST /api/session/edgar or supply both "
                f"{EDGAR_NAME_HEADER} and {EDGAR_EMAIL_HEADER} headers."
            ),
        )

    edgar = settings.edgar
    if edgar.identity_name and edgar.identity_email:
        try:
            fallback = EdgarIdentity.from_strings(edgar.identity_name, edgar.identity_email)
        except ValueError as exc:
            raise http_error(
                status_code=503,
                error="edgar_identity_unavailable",
                message="Server-side EDGAR identity is misconfigured.",
                hint=str(exc),
            ) from exc
        audit_log("edgar_identity_resolved", detail="resolver=admin_env")
        return fallback

    raise http_error(
        status_code=503,
        error="edgar_identity_unavailable",
        message="No EDGAR identity is configured for this request.",
        hint=(
            "Set EDGAR_IDENTITY_NAME and EDGAR_IDENTITY_EMAIL on the server, "
            "or supply a per-session identity."
        ),
    )


# ---------------------------------------------------------------------------
# Per-request provider-key header parsing
# ---------------------------------------------------------------------------


# All ``X-Provider-Key-*`` headers are masked at the access-log layer
# (see ``api.access_log.REDACTED_HEADER_PREFIXES``); the prefix below is
# the canonical lowercase form the parser keys on.
PROVIDER_KEY_HEADER_PREFIX = "x-provider-key-"


# Provider names land in URLs / config / logs.  Restrict the alphabet to
# the same lower-case slug shape ``ProviderRegistry._ENTRIES`` advertises;
# this prevents header-injected weirdness (case mismatches, unicode
# look-alikes, accidental newlines) from being treated as a "valid"
# provider.  A bounded length is defence-in-depth against pathological
# header floods.
_PROVIDER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def parse_provider_key_headers(
    headers: Mapping[str, str],
) -> dict[str, str]:
    """Extract per-provider keys from ``X-Provider-Key-{provider}`` headers.

    Returns a ``{provider: api_key}`` mapping suitable for
    :func:`header_resolver`.  Headers whose suffix fails the
    :data:`_PROVIDER_NAME_RE` shape check or whose value is empty are
    silently ignored — the caller never receives a partial / unsafe
    parse.  No raw value ever appears in this function's logs (the
    header-redaction layer covers the access log; the resolver itself is
    the single audit-logged seam).
    """
    parsed: dict[str, str] = {}
    for name, value in headers.items():
        lowered = name.lower()
        if not lowered.startswith(PROVIDER_KEY_HEADER_PREFIX):
            continue
        provider = lowered[len(PROVIDER_KEY_HEADER_PREFIX) :]
        if not _PROVIDER_NAME_RE.match(provider):
            continue
        if not value:
            continue
        parsed[provider] = value
    return parsed


def header_resolver(headers_map: Mapping[str, str]) -> ApiKeyResolver:
    """Adapt a parsed header map to the ``ApiKeyResolver`` shape.

    Mirrors :func:`encrypted_user_resolver`: on each non-``None`` hit emit a
    single ``credential_resolved`` audit line carrying only
    ``mask_secret``-tailed values, so a credential's
    actually-resolved-from-header lineage is greppable in operator logs.

    The map is consumed by reference; callers MUST treat it as
    short-lived (per-request) and never let it escape the request
    scope — keys live as plain strings in the dict and the dict's
    lifetime is the credential's exposure window.
    """

    def resolver(provider: str) -> str | None:
        value = headers_map.get(provider)
        if value is not None:
            audit_log(
                "credential_resolved",
                detail=(f"resolver=header provider={provider} key_tail={mask_secret(value)}"),
            )
        return value

    return resolver


# ---------------------------------------------------------------------------
# Per-request credential resolver chain
# ---------------------------------------------------------------------------


def request_scoped_resolver(
    request: Request,
    *,
    extra_resolvers: Callable[[str], str | None] | None = None,
) -> ApiKeyResolver:
    """Build a resolver chain for the current request.

    Composition (first hit wins):

    1. **Per-request headers** (``X-Provider-Key-{provider}``) —
       short-lived, opt-in, scoped to one request. The parser runs up
       front so the chain stays O(1) per lookup.
    2. ``extra_resolvers`` — caller-supplied front of the chain. Used
       by tests and by future surfaces that need a tier in front of the
       header layer; production routes pass nothing.
    3. **Encrypted user store** keyed by ``ADMIN_USER_ID`` when both
       (a) the store exists on ``app.state`` and (b) the signed-in
       account is an admin (:func:`is_admin_request`).
    4. ``default_api_key_resolver`` — process-environment fallback.

    Returns a callable of the
    :data:`~sec_generative_search.providers.factory.ApiKeyResolver`
    shape that plugs straight into ``build_embedder`` /
    ``build_llm_provider``.
    """
    chain: list[ApiKeyResolver] = []

    header_keys = parse_provider_key_headers(request.headers)
    if header_keys:
        chain.append(header_resolver(header_keys))

    if extra_resolvers is not None:
        chain.append(extra_resolvers)

    encrypted = getattr(request.app.state, "encrypted_credential_store", None)
    if encrypted is not None and is_admin_request(request):
        chain.append(encrypted_user_resolver(encrypted, ADMIN_USER_ID))

    chain.append(default_api_key_resolver)

    return chain_resolvers(*chain)
