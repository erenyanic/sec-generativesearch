"""Rate limits and the session lookup, in D25's order (WI-2.4).

Three pure-ASGI layers, outermost first (``create_app`` puts the origin check
between the last two):

    - :class:`AddressLimitMiddleware` — routes used before sign-in, by the
      caller's address.
    - :class:`SessionLookupMiddleware` — who is signed in, or which machine calls,
      for every route that needs an account.  The role gate and the route read the
      answer.
    - :class:`AccountLimitMiddleware` — routes that need an account, by account.
      Every admin has limits of their own, like anybody else, and so has every
      machine token (D45).

The bucket is the route's entry in ``ROUTE_POLICIES``; the counts are in
PostgreSQL (:mod:`sec_generative_search.database.rate_counters`).  An outage
there is ``503``: a request that cannot be counted, or whose session cannot be
read, does not pass.

Signing in counts failures only (D4): the address here, the username in the
login route, which is the first to read the body.

These layers wait for PostgreSQL in threads of their own (:func:`run_check`),
never in the pool that runs the routes, so slow routes cannot hold up the checks.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor

from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sec_generative_search.api.dependencies import (
    SESSION_SCOPE_KEY,
    TOKEN_SCOPE_KEY,
    client_ip,
    read_bearer_token,
    read_session_cookie,
)
from sec_generative_search.api.errors import as_response, database_error, rate_limited
from sec_generative_search.api.middleware import resolve_policy_cached
from sec_generative_search.api.policies import RouteRole
from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.exceptions import DatabaseError
from sec_generative_search.core.logging import get_logger
from sec_generative_search.database.machine_tokens import MachineToken
from sec_generative_search.database.rate_counters import LOGIN_BUCKET, RateCounterStore, Subject
from sec_generative_search.database.sessions import Session

__all__ = [
    "AccountLimitMiddleware",
    "AddressLimitMiddleware",
    "SessionLookupMiddleware",
    "run_check",
]

logger = get_logger(__name__)

# How a log line names whose limit was reached.
_SUBJECT_FIELDS = {
    Subject.ACCOUNT: "user_id",
    Subject.ADDRESS: "client_ip",
    Subject.TOKEN: "token_id",
}

# As many checks as may wait at once.  More than the pool has connections: in an
# outage each one waits two seconds for its 503.
_CHECK_THREADS = 32

_check_threads = ThreadPoolExecutor(max_workers=_CHECK_THREADS, thread_name_prefix="request-check")


async def run_check[**P, T](func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run a blocking check in the checks' own threads; its log lines keep the request ID."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _check_threads, lambda: context.run(func, *args, **kwargs)
    )


def count_if_refused[T](counters: RateCounterStore, username: str, prove: Callable[[], T]) -> T:
    """Run a check of a password proof under the per-username limit (D4).

    Only a refused proof counts. The attempt is counted first and given back if it
    succeeds, so guesses made at the same moment cannot all pass under the limit.
    """
    limit = get_settings().api.rate_limit_login_per_username
    if limit <= 0:
        return prove()
    wait = counters.hit(LOGIN_BUCKET, Subject.USERNAME, username, limit)
    if wait > 0:
        raise rate_limited(LOGIN_BUCKET, limit, wait)
    result = prove()
    counters.give_back(LOGIN_BUCKET, Subject.USERNAME, username)
    return result


async def _refuse_failed_check(
    scope: Scope, receive: Receive, send: Send, exc: DatabaseError
) -> None:
    # The details are the SQLSTATE and the error class only (rule C).
    logger.error("A request could not be checked: %s", exc.details)
    await as_response(database_error(exc))(scope, receive, send)


async def _admit(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    bucket: str,
    subject: Subject,
    value: str | int,
    limit: int,
) -> bool:
    """Count the request, or answer ``429`` (``503`` in an outage) and return ``False``."""
    counters = scope["app"].state.rate_counters
    try:
        wait = await run_check(counters.hit, bucket, subject, value, limit)
    except DatabaseError as exc:
        await _refuse_failed_check(scope, receive, send, exc)
        return False
    if wait == 0:
        return True
    logger.warning(
        "Rate limit exceeded: %s, %s=%s on %s %s (limit=%d/min)",
        bucket,
        _SUBJECT_FIELDS[subject],
        value,
        scope.get("method", ""),
        scope.get("path", ""),
        limit,
    )
    await as_response(rate_limited(bucket, limit, wait))(scope, receive, send)
    return False


class AddressLimitMiddleware:
    """Limit the routes used before sign-in, by the caller's address.

    *limits* are requests per minute by bucket; ``0`` switches a bucket off.
    The address is ``scope["client"]``, which uvicorn takes from
    ``X-Forwarded-For`` only behind a trusted proxy (D42).
    """

    def __init__(self, app: ASGIApp, *, limits: Mapping[str, int]) -> None:
        self.app = app
        self._limits = limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        policy = resolve_policy_cached(scope)
        bucket = policy.rate_category
        limit = 0 if bucket is None else self._limits[bucket]
        if policy.role is not RouteRole.ANONYMOUS or bucket is None or limit <= 0:
            await self.app(scope, receive, send)
            return

        address = client_ip(HTTPConnection(scope))
        if not await _admit(
            scope,
            receive,
            send,
            bucket=bucket,
            subject=Subject.ADDRESS,
            value=address,
            limit=limit,
        ):
            return
        if bucket != LOGIN_BUCKET:
            await self.app(scope, receive, send)
            return

        # Counted before the attempt and given back unless it failed, so attempts
        # made at the same moment cannot all pass under the limit.
        failed = False

        async def watch(message: Message) -> None:
            nonlocal failed
            if message["type"] == "http.response.start":
                failed = message["status"] == 401
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            if not failed:
                counters = scope["app"].state.rate_counters
                try:
                    await run_check(counters.give_back, bucket, Subject.ADDRESS, address)
                except DatabaseError as exc:
                    # The answer is out already; the count is gone in two minutes.
                    logger.warning("A sign-in stayed counted: %s", exc.details)


class SessionLookupMiddleware:
    """Read who is signed in, once per request, on every route that needs an account.

    The role gate (``enforce_route_role``) and the route take the answer from the
    request.  Without a cookie nothing is asked of the database; an outage is
    ``503``, never "no session" (D74).

    On a route that takes a machine's access token, a request with one is looked up by
    the token alone (D45).  Everywhere else a token costs no query and counts for
    nothing.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        policy = resolve_policy_cached(scope)
        if policy.role is RouteRole.ANONYMOUS:
            await self.app(scope, receive, send)
            return

        connection, state = HTTPConnection(scope), scope["app"].state
        session: Session | None = None
        token: MachineToken | None = None
        bearer = read_bearer_token(connection) if policy.permission is not None else None
        try:
            if bearer is not None:
                token = await run_check(state.machine_tokens.resolve, bearer)
            else:
                raw = read_session_cookie(connection)
                store = getattr(state, "session_store", None)
                if raw is not None and store is not None:
                    session = await run_check(store.resolve, raw)
        except DatabaseError as exc:
            await _refuse_failed_check(scope, receive, send, exc)
            return
        scope[SESSION_SCOPE_KEY] = session
        scope[TOKEN_SCOPE_KEY] = token
        await self.app(scope, receive, send)


class AccountLimitMiddleware:
    """Limit an account's or a machine token's requests, wherever they come from (D4, D45).

    A request with neither passes: the role gate refuses it.
    """

    def __init__(self, app: ASGIApp, *, limits: Mapping[str, int]) -> None:
        self.app = app
        self._limits = limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            session: Session | None = scope.get(SESSION_SCOPE_KEY)
            token: MachineToken | None = scope.get(TOKEN_SCOPE_KEY)
            caller = (
                (Subject.TOKEN, token.id)
                if token is not None
                else (Subject.ACCOUNT, session.user_id)
                if session is not None
                else None
            )
            bucket = resolve_policy_cached(scope).rate_category
            limit = 0 if bucket is None else self._limits[bucket]
            if (
                caller is not None
                and bucket is not None
                and limit > 0
                and not await _admit(
                    scope,
                    receive,
                    send,
                    bucket=bucket,
                    subject=caller[0],
                    value=caller[1],
                    limit=limit,
                )
            ):
                return
        await self.app(scope, receive, send)
