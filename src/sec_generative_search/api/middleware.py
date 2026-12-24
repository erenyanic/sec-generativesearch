"""ASGI middleware stack for the FastAPI surface.

Stack ordering matters and is documented at the call site
(:func:`sec_generative_search.api.app.create_app`).  Read top-to-bottom
of the ``add_middleware`` block as outermost-to-innermost — the
*last-added* middleware is the *first* to see an inbound request.

Components in this module:

    - :class:`CorrelationIdMiddleware` — pure ASGI; binds a per-request
      correlation ID and echoes it as ``X-Request-ID``.
    - :class:`SecurityHeadersMiddleware` — pure ASGI; appends fixed
      response headers (CSP, X-Frame-Options, ...).  It also logs, once,
      that authenticated traffic arrives over plain HTTP.
    - :class:`CrashMiddleware` — pure ASGI; answers an unexpected
      exception inside the two above, so a 500 carries their headers.
    - :class:`ContentSizeLimitMiddleware` — pure ASGI; rejects oversize
      bodies before they reach a handler, defends against chunked
      transfer encoding mid-stream.
    - :class:`OriginCheckMiddleware` — pure ASGI; refuses a request that
      changes data when another site's page sent it.

The rate limits and the session lookup are in
:mod:`sec_generative_search.api.limits`.

CORS is supplied by Starlette's :class:`CORSMiddleware` directly; we do
not wrap it.

Security notes:

    - Every bespoke middleware is **pure ASGI** — no
      ``BaseHTTPMiddleware`` remains, so none pays the per-request
      task-group + memory-stream hop, and the correlation-ID
      ``ContextVar`` stays visible to the same task that runs the route.
    - All bespoke middlewares are dependency-free outside the Python
      standard library, Starlette, and ``core.logging``.  Do not add
      provider, database, or chromadb imports here.
    - The route's policy is resolved **once per request** and cached on the
      ASGI ``scope`` (:func:`resolve_policy_cached`), so every layer shares
      the single :func:`~sec_generative_search.api.policies.resolve_policy`
      scan.
    - The error responses sent from middleware MUST carry the same
      :data:`~sec_generative_search.api.errors.ErrorEnvelope` shape as
      handler-raised errors so downstream consumers do not need to
      branch on response source.
"""

from __future__ import annotations

import json

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sec_generative_search.api.errors import envelope, internal_error
from sec_generative_search.api.policies import RoutePolicy, RouteRole, resolve_policy
from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.correlation import (
    new_correlation_id,
    reset_correlation_id,
    set_correlation_id,
    validate_request_id,
)
from sec_generative_search.core.logging import get_logger

__all__ = [
    "DEFAULT_MAX_CONTENT_LENGTH",
    "REQUEST_ID_HEADER",
    "ContentSizeLimitMiddleware",
    "CorrelationIdMiddleware",
    "CrashMiddleware",
    "OriginCheckMiddleware",
    "SecurityHeadersMiddleware",
    "resolve_policy_cached",
]


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Per-request policy cache
# ---------------------------------------------------------------------------


# Scope key under which the resolved :class:`RoutePolicy` is memoised, so the
# layers share one scan of the table per request.  Namespaced to avoid colliding
# with any ASGI-server or framework key on the scope.
_POLICY_SCOPE_KEY = "sec_generative_search.route_policy"


def resolve_policy_cached(scope: Scope) -> RoutePolicy:
    """Resolve — and memoise on ``scope`` — the route's policy.

    Whichever layer asks first fills the cache; the others read it.
    """
    cached = scope.get(_POLICY_SCOPE_KEY)
    if cached is not None:
        return cached
    policy = resolve_policy(scope.get("path", ""), scope.get("method", ""))
    scope[_POLICY_SCOPE_KEY] = policy
    return policy


# ---------------------------------------------------------------------------
# Correlation ID
# ---------------------------------------------------------------------------


# Both the inbound (operator-supplied) and outbound (echoed) header name.
REQUEST_ID_HEADER = b"x-request-id"


class CorrelationIdMiddleware:
    """Bind a per-request correlation ID and echo it as ``X-Request-ID``.

    Pure ASGI — avoids the ``BaseHTTPMiddleware`` threadpool hop so the
    :class:`~contextvars.ContextVar` it sets stays visible to the same
    task that runs the route, retrieval, and generation. The ID is:

    - adopted from an inbound ``X-Request-ID`` **only** when it passes
      :func:`~sec_generative_search.core.correlation.validate_request_id`
      (bounded alphanumeric/``-``/``_``; CR/LF and control characters
      rejected — a log/header-injection guard); otherwise
    - freshly minted.

    The ID is echoed back on the ``http.response.start`` headers so a
    caller can correlate its request with server logs, and it is reset
    in ``finally`` so the ContextVar never leaks across requests sharing
    a worker.

    Placed outermost among the bespoke middlewares (just inside CORS) so
    even rate-limit rejections and oversize-body 413s emit log records —
    and a response header — carrying the ID.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        raw = headers.get(REQUEST_ID_HEADER)
        inbound: str | None = None
        if raw is not None:
            # Header bytes are latin-1 on the wire; a decode failure or a
            # shape-check miss both fall through to a freshly minted ID.
            try:
                inbound = validate_request_id(raw.decode("latin-1"))
            except (UnicodeDecodeError, ValueError):
                inbound = None

        correlation_id = inbound or new_correlation_id()
        cid_bytes = correlation_id.encode("ascii")
        token = set_correlation_id(correlation_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                # Drop any X-Request-ID the app set so the response
                # carries exactly the one we bound, never a duplicate.
                response_headers = [
                    (n, v) for n, v in message.get("headers", []) if n != REQUEST_ID_HEADER
                ]
                response_headers.append((REQUEST_ID_HEADER, cid_bytes))
                message["headers"] = response_headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            reset_correlation_id(token)


# ---------------------------------------------------------------------------
# Security headers
# ---------------------------------------------------------------------------


_CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "base-uri 'self'",
        "frame-ancestors 'none'",
        "img-src 'self' data: blob: https:",
        "font-src 'self' data: https:",
        "style-src 'self' 'unsafe-inline'",
        "script-src 'self'",
        "connect-src 'self' ws: wss:",
    ]
)

_PERMISSIONS_POLICY = (
    "camera=(), microphone=(), geolocation=(), payment=(), usb=(), interest-cohort=()"
)

_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"x-xss-protection", b"1; mode=block"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
    (b"content-security-policy", _CONTENT_SECURITY_POLICY.encode()),
    (b"permissions-policy", _PERMISSIONS_POLICY.encode()),
)

# Header names we force onto every response — computed once at import
# time rather than rebuilt per response inside the send hook.
_FORCED_SECURITY_HEADER_NAMES: frozenset[bytes] = frozenset(name for name, _ in _SECURITY_HEADERS)


class SecurityHeadersMiddleware:
    """Append a fixed set of security headers to every HTTP response.

    A response of a route that needs an account also carries
    ``Cache-Control: no-store``, refusals included, whatever the route set
    itself (rule A, D28).

    Pure ASGI — intercepts the ``http.response.start`` message and
    extends the headers list directly.  Avoids Starlette's
    ``BaseHTTPMiddleware`` threadpool dispatch, which adds latency for
    a no-op pass-through.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._insecure_warned = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        self._maybe_warn_insecure_transport(scope)
        no_store = resolve_policy_cached(scope).role is not RouteRole.ANONYMOUS

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                # Filter out any header we are about to set so the final
                # response carries exactly one of each (callers that try
                # to override are silently corrected, not duplicated).
                headers = [(n, v) for n, v in headers if n not in _FORCED_SECURITY_HEADER_NAMES]
                headers.extend(_SECURITY_HEADERS)
                if no_store:
                    headers = [(n, v) for n, v in headers if n.lower() != b"cache-control"]
                    headers.append((b"cache-control", b"no-store"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)

    def _maybe_warn_insecure_transport(self, scope: Scope) -> None:
        """Log once that credentials travel over plain HTTP.

        On every request, refused ones included, so a misconfigured deployment
        is noticed whatever the outcome.
        """
        if self._insecure_warned:
            return
        api = get_settings().api
        if not (api.key or api.admin_key or api.edgar_session_required):
            return
        forwarded_proto = _header(scope, b"x-forwarded-proto") or ""
        if forwarded_proto.split(",", 1)[0].strip().lower() != "http":
            return
        self._insecure_warned = True
        logger.warning(
            "Insecure transport detected (X-Forwarded-Proto=http) while "
            "authentication or per-session EDGAR credentials are enabled. "
            "Scenarios B/C require TLS — terminate HTTPS at the reverse "
            "proxy or launch uvicorn with --ssl-certfile/--ssl-keyfile."
        )


# ---------------------------------------------------------------------------
# Unexpected exceptions
# ---------------------------------------------------------------------------


class CrashMiddleware:
    """Answer an unexpected exception with the generic 500, like any other answer.

    Starlette's own catch-all runs outside every middleware: its 500 had no
    request ID, no security header and no ``Cache-Control: no-store``, and its log
    line no ID.  This layer sits just inside the two that add them.

    Once the response has started there is nothing left to replace, so the
    exception goes on and the server cuts the connection.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watch(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, watch)
        except Exception as exc:
            if started:
                raise
            response = internal_error(scope.get("method", ""), scope.get("path", ""), exc)
            await response(scope, receive, send)


# ---------------------------------------------------------------------------
# Content size limit
# ---------------------------------------------------------------------------


# 1 MiB.  Matches the nginx ``client_max_body_size`` we expect at the
# reverse proxy; the in-process check is defence in depth for direct
# uvicorn access (local dev without a proxy).
DEFAULT_MAX_CONTENT_LENGTH = 1 * 1024 * 1024


class ContentSizeLimitMiddleware:
    """Reject oversize request bodies, per-route.

    The effective bound is the **smaller** of:

    1. The constructor's ``max_bytes`` (global ceiling — kept for the
       scenarios in which an operator wants a tighter cap than any
       route's table entry, e.g. an ingress proxy is already enforcing
       a smaller limit and we want consistency below it).
    2. The route policy's ``max_body_bytes`` resolved from
       :func:`~sec_generative_search.api.policies.resolve_policy`.

    Two layers of defence inside the chosen bound:

    1. *Content-Length check* — short-circuits before reading the body
       when the declared size already exceeds the limit.
    2. *Stream-counting wrapper* — intercepts ``http.request`` messages
       and tallies the bytes received so far.  Rejects mid-stream when
       the tally exceeds the limit, which catches chunked transfer
       encoding (no ``Content-Length`` header).  The route never runs: it
       sees a client that went away, not the end of a shorter body, or a
       complete JSON document followed by padding would be acted on and
       then answered 413.

    The mid-stream 413 is only substituted while the app has **not yet**
    sent ``http.response.start``.  Every current route reads its whole
    body before responding, so that is the reachable path; but a
    hypothetical handler that starts responding before draining the body
    would have its status line already on the wire when the tally trips
    — the middleware then lets that in-flight response finish untouched
    rather than emitting a **second** ``http.response.start`` (an ASGI
    protocol violation the server surfaces as a broken connection).  The
    body cap is still enforced in that case: the stream-counting wrapper
    stops feeding the app once the limit is exceeded.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int = DEFAULT_MAX_CONTENT_LENGTH) -> None:
        self.app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # The route's own cap (the policy is resolved once per request), clamped by the global
        # ceiling so a tighter constructor-supplied bound always wins.
        policy_max = resolve_policy_cached(scope).max_body_bytes
        effective_max = min(policy_max, self._max_bytes)

        headers = dict(scope.get("headers", []))
        content_length_raw = headers.get(b"content-length")

        if content_length_raw is not None:
            try:
                length = int(content_length_raw)
            except (ValueError, UnicodeDecodeError):
                await self._send_payload_error(
                    send,
                    status=400,
                    error="invalid_content_length",
                    message="Invalid Content-Length header.",
                    hint="Send Content-Length as an unsigned decimal integer.",
                )
                return

            if length > effective_max:
                await self._send_payload_error(
                    send,
                    status=413,
                    error="payload_too_large",
                    message=(
                        f"Request body too large ({length:,} bytes). "
                        f"Maximum allowed: {effective_max:,} bytes."
                    ),
                    hint="Reduce the request payload size.",
                )
                return

        bytes_received = 0
        rejected = False
        response_started = False

        async def receive_with_limit() -> Message:
            nonlocal bytes_received, rejected
            if rejected:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                bytes_received += len(message.get("body", b""))
                if bytes_received > effective_max:
                    rejected = True
            if rejected:
                if response_started:
                    return {"type": "http.request", "body": b"", "more_body": False}
                return {"type": "http.disconnect"}
            return message

        async def send_with_guard(message: Message) -> None:
            nonlocal response_started
            # If the tally has tripped but the app has NOT yet committed
            # to a response, swallow its start/body so we can substitute
            # our own 413 after it returns. Once ``http.response.start``
            # has passed through, the status line + headers are already
            # on the wire and a 413 can no longer be substituted — so we
            # stop guarding and let the app's in-flight response finish
            # untouched (sending our own start now would be a second
            # ``http.response.start``, an ASGI protocol violation). The
            # body cap is still enforced regardless: ``receive_with_limit``
            # stops feeding the app once the limit is exceeded.
            if (
                rejected
                and not response_started
                and message["type"]
                in (
                    "http.response.start",
                    "http.response.body",
                )
            ):
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive_with_limit, send_with_guard)
        except Exception:
            # Reading a body that was cut off here may raise; the answer is 413.
            if not rejected or response_started:
                raise

        # Only issue the 413 when the app never began responding. If the
        # response already started, we cannot override it — the cap was
        # still enforced on the received body, and emitting a start here
        # would be a duplicate.
        if rejected and not response_started:
            await self._send_payload_error(
                send,
                status=413,
                error="payload_too_large",
                message=(
                    f"Request body too large (>{effective_max:,} bytes). "
                    f"Maximum allowed: {effective_max:,} bytes."
                ),
                hint="Reduce the request payload size.",
            )

    @staticmethod
    async def _send_payload_error(
        send: Send,
        *,
        status: int,
        error: str,
        message: str,
        hint: str,
    ) -> None:
        body = json.dumps(envelope(error=error, message=message, hint=hint)).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


# ---------------------------------------------------------------------------
# Origin check
# ---------------------------------------------------------------------------


def _header(scope: Scope, wanted: bytes) -> str | None:
    """The first *wanted* header (lower-case) of the request, or ``None``."""
    for name, value in scope.get("headers", []):
        if name == wanted:
            return value.decode("latin-1")
    return None


# Requests with these methods change nothing (RFC 9110, section 9.2.1).
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})


class OriginCheckMiddleware:
    """Refuse a request that changes data when another site's page sent it (D2).

    A second lock behind the cookie's ``SameSite=Strict``: that one lets a
    sibling subdomain through, this one does not.

    The browser says where a request comes from, and a page cannot forge it:
    ``Sec-Fetch-Site`` where the browser sends it, otherwise ``Origin``
    compared with ``Host``.  ``Sec-Fetch-Site`` comes first because it stays
    true behind the Next.js proxy, which changes ``Host``.  A request with
    neither header is not from a browser, so nobody's cookie was attached
    behind their back.  ``API_CORS_ORIGINS`` names the origins allowed besides
    our own; the server's own WebSocket route checks it itself.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method", "") in _SAFE_METHODS
            or self._is_ours(scope)
        ):
            await self.app(scope, receive, send)
            return
        # The origin is another site's address, not a secret, but it is caller
        # input: it stays out of the line.
        logger.warning(
            "Cross-site request refused: %s %s", scope.get("method", ""), scope.get("path", "")
        )
        await JSONResponse(
            status_code=403,
            content=envelope(
                error="cross_site_request",
                message="This request did not come from the application's own pages.",
            ),
        )(scope, receive, send)

    @staticmethod
    def _is_ours(scope: Scope) -> bool:
        origin = _header(scope, b"origin")
        if origin is not None and origin in get_settings().api.cors_origins:
            return True
        site = _header(scope, b"sec-fetch-site")
        if site is not None:
            # "none": the person started it, not a page.
            return site in {"same-origin", "none"}
        if origin is None:
            return True
        _, separator, host = origin.partition("://")
        return bool(separator) and host.lower() == (_header(scope, b"host") or "").lower()
