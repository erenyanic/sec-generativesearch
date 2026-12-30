"""The route policy table: who may call each route, its rate bucket, its body cap.

Single source of truth consulted by

- :func:`~sec_generative_search.api.dependencies.enforce_route_role`
  (the role; rule A, D28),
- the rate limits in :mod:`sec_generative_search.api.limits` (the bucket), and
- :class:`~sec_generative_search.api.middleware.ContentSizeLimitMiddleware`
  (per-route body cap).

Design notes
------------

- The table is **code, not configuration**.  A misconfigured body
  cap on a destructive route is a worse footgun than the absence of
  an env knob, and operator-tunable caps would diverge between
  deployments under no-one's audit.  The schema-layer bounds in
  ``api/schemas.py`` defend content semantics; this defends memory
  before any handler runs.
- **Every route has an entry.** A route without one needs an admin
  (:data:`DEFAULT_POLICY`), so forgetting an entry closes the route instead
  of opening it; ``tests/api/test_security_route_inventory.py`` fails too.
- The table names each route's bucket; how many requests a minute it
  allows is ``ApiSettings.rate_limit_<bucket>``.  **Whose** requests are
  counted follows from the role: the caller's address on an anonymous
  route, the account on every other (D4).
- Lookup is **first-hit-wins** over an ordered tuple.  More-specific
  prefixes (e.g. ``/api/filings/delete-by-ids``) MUST appear before
  their parent (``/api/filings``).
- Path matching uses ``==`` *or* ``startswith(prefix + "/")``.  A
  bare ``startswith`` would let ``/api/searcher`` collide with the
  ``/api/search`` entry, leaking a stricter cap onto an unrelated
  route.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from sec_generative_search.core.security import TokenPermission

__all__ = [
    "DEFAULT_POLICY",
    "ROUTE_POLICIES",
    "RoutePolicy",
    "RouteRole",
    "all_rate_categories",
    "find_policy",
    "resolve_policy",
]


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class RouteRole(StrEnum):
    """Who may call a route."""

    #: No account needed.  Making a route anonymous is a security decision.
    ANONYMOUS = "anonymous"
    #: Any signed-in account, for its own rows.
    USER = "user"
    #: An account with the admin role, read from PostgreSQL on every request.
    ADMIN = "admin"


@dataclass(frozen=True, slots=True)
class RoutePolicy:
    """Effective per-route policy.

    ``role`` has no default: every entry states who may call its route.

    ``permission`` opens the route to a machine's access token with that
    permission, besides the accounts of ``role`` (D45).  ``None``, the default,
    means no token opens it.  Naming one is a security decision.

    ``rate_category=None`` means the route is not counted: the health check,
    the salt lookup (D4) and the WebSocket.  ``max_body_bytes`` is
    inclusive of headers' declared ``Content-Length`` and of the
    running tally of streamed body bytes.
    """

    role: RouteRole
    rate_category: str | None
    max_body_bytes: int
    permission: TokenPermission | None = None


# ---------------------------------------------------------------------------
# Bounds catalogue
# ---------------------------------------------------------------------------


_KIB = 1024
_MIB = 1024 * 1024

# A body that carries a person's vault: the schemas allow 64 KiB of base64url for
# it, plus the salt, proof, locked data key and a link's token.
_VAULT_BODY = 96 * _KIB


# A chat turn: the largest question and answer (``core/vault_formats.py``) as
# base64url, plus the turn's ID.
_CHAT_BODY = 720 * _KIB


# Chat turns coming back after a forgotten password, in batches that the browser
# keeps below this (``frontend/src/lib/chat-history.ts``). The largest turn fits. The
# middleware's ceiling for every route is the same.
_RESTORE_BODY = 1 * _MIB


# Fallback for any path not matched by the table.  Admin only, so a route
# that somebody forgot to list is closed.  The ``general`` rate
# bucket and the historical 1 MiB cap are deliberately preserved.
DEFAULT_POLICY = RoutePolicy(RouteRole.ADMIN, rate_category="general", max_body_bytes=1 * _MIB)


# Each entry: ``(path_prefix, method or None, policy)``.
#
# Method ``None`` matches any HTTP verb on that prefix.  Order is
# load-bearing: ``/api/filings/delete-by-ids`` MUST come before
# ``/api/filings`` so the longer prefix wins, and the (POST, /api/rag/*)
# entries must cover plan / query / stream individually because each
# carries a different worst-case payload envelope.
ROUTE_POLICIES: tuple[tuple[str, str | None, RoutePolicy], ...] = (
    # Health is unauthenticated; the rate limiter is skipped so that a
    # liveness probe storm cannot trigger 429 on the very signal that
    # tells the orchestrator the API is alive.  The body cap still
    # applies and rejects spurious large declared payloads.
    (
        "/api/health",
        None,
        RoutePolicy(RouteRole.ANONYMOUS, rate_category=None, max_body_bytes=1 * _KIB),
    ),
    # The session's EDGAR identity: a name and an address (rejected at the
    # schema layer for control characters).
    (
        "/api/session/edgar",
        None,
        RoutePolicy(RouteRole.USER, rate_category="session", max_body_bytes=4 * _KIB),
    ),
    # User-tier authentication. The ``login`` bucket counts failed attempts
    # only, per address here and per username in the route; both must allow
    # the attempt. Looking up a salt is not an attempt and is not counted: the
    # sign-in page does it on every load (D4).
    # ``password``, ``session`` (DELETE / sign-out) and ``sessions`` ride the
    # ``session`` bucket — they are not the online-guess surface. Signing out
    # needs no live session: it also clears the cookie of an ended one.
    (
        "/api/auth/login-params",
        "POST",
        RoutePolicy(RouteRole.ANONYMOUS, rate_category=None, max_body_bytes=1 * _KIB),
    ),
    (
        "/api/auth/login",
        "POST",
        RoutePolicy(RouteRole.ANONYMOUS, rate_category="login", max_body_bytes=1 * _KIB),
    ),
    (
        "/api/auth/password",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="session", max_body_bytes=1 * _KIB),
    ),
    (
        "/api/auth/session",
        "DELETE",
        RoutePolicy(RouteRole.ANONYMOUS, rate_category="session", max_body_bytes=1 * _KIB),
    ),
    (
        "/api/auth/sessions",
        "DELETE",
        RoutePolicy(RouteRole.USER, rate_category="session", max_body_bytes=1 * _KIB),
    ),
    # Completing an enrolment: the signed one-time link is the proof.
    (
        "/api/auth/enrol",
        "POST",
        RoutePolicy(RouteRole.ANONYMOUS, rate_category="general", max_body_bytes=_VAULT_BODY),
    ),
    (
        "/api/auth/vault",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=_VAULT_BODY),
    ),
    # A page load: the vault, the session's unlocking piece and a renewed cookie.
    (
        "/api/auth/vault",
        "GET",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # The organisation's locked copy of one's data key; refused unless that mode is on.
    (
        "/api/auth/escrow",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=2 * _KIB),
    ),
    # The list of accounts changes nothing, and the page reads it after every action.
    (
        "/api/admin/users",
        "GET",
        RoutePolicy(RouteRole.ADMIN, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Admin user management. ``delete`` bucket reuses the
    # destructive-tier rate so a stolen admin session cannot churn user
    # rows in a tight loop.
    (
        "/api/admin/users",
        None,
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=4 * _KIB),
    ),
    # Access tokens for machines (D45). Making one is as consequential as
    # inviting somebody, so it shares the destructive bucket.
    (
        "/api/admin/tokens",
        None,
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=4 * _KIB),
    ),
    # Scheduled demo reset (F27): no account, because the route checks its own
    # token (``verify_demo_reset_token``) until WI-2.10 deletes it. Rides the
    # destructive ``delete`` bucket like every other corpus-wide write; a
    # 1 KiB cap refuses a body the route never reads.
    (
        "/api/admin/demo-reset",
        "POST",
        RoutePolicy(RouteRole.ANONYMOUS, rate_category="delete", max_body_bytes=1 * _KIB),
    ),
    # Provider-key validation: bound generously above the worst-case
    # envelope (provider slug + bearer key + optional model name).
    (
        "/api/providers/validate",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="validate", max_body_bytes=16 * _KIB),
    ),
    # Catalogue refresh trigger: admin-gated POST with no body. It drives an
    # outbound HTTPS fetch, so it rides the destructive ``delete`` bucket — a
    # stolen admin session must not be able to hammer the upstream metadata source
    # in a tight loop. MUST precede the ``/api/providers`` GET entry so the
    # longer prefix wins. 1 KiB cap defends against declared-Content-Length
    # probes against a body-free route.
    (
        "/api/providers/catalogue",
        "POST",
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=1 * _KIB),
    ),
    # Provider health: what the installation's calls ran into. MUST precede the
    # ``/api/providers`` GET entry.
    (
        "/api/providers/health",
        "GET",
        RoutePolicy(RouteRole.ADMIN, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Provider catalogue: read-tier GET with no body. Tight cap defends
    # against declared-Content-Length probes against an authenticated
    # route. MUST come after ``/api/providers/validate`` (which pins the
    # POST verb) so the longer path keeps priority on its own method.
    (
        "/api/providers",
        "GET",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Retrieval-only search.  Query is ≤ 1024 chars at the schema
    # layer; list filters are ≤ 50 entries.  32 KiB clears that with
    # margin for client whitespace / quoting.
    (
        "/api/search",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="search", max_body_bytes=32 * _KIB),
    ),
    # RAG endpoints: ``/plan`` carries only the raw query envelope;
    # ``/query`` and ``/stream`` carry the full ``QueryPlanSchema``.
    (
        "/api/rag/plan",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="rag", max_body_bytes=16 * _KIB),
    ),
    (
        "/api/rag/query",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="rag", max_body_bytes=64 * _KIB),
    ),
    (
        "/api/rag/stream",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="rag", max_body_bytes=64 * _KIB),
    ),
    # One's own chats that wait for a forgotten password: prove it, bring them back.
    (
        "/api/chats/former",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=_RESTORE_BODY),
    ),
    # One's own chat history, encrypted by the browser (D10): list, read, add, delete.
    (
        "/api/chats",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=_CHAT_BODY),
    ),
    (
        "/api/chats",
        None,
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Following and cancelling ingest tasks. Whose tasks is the route's check
    # (``may_reach_task``): one's own, or anyone's for an admin (D3).
    (
        "/api/ingest/tasks",
        None,
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # The WebSocket for live progress. The HTTP gate and limits do not see it;
    # the route itself asks for the session and the task's owner.
    (
        "/ws/ingest",
        None,
        RoutePolicy(RouteRole.USER, rate_category=None, max_body_bytes=1 * _KIB),
    ),
    # Ingestion surface; rate bucket preserved.
    (
        "/api/ingest",
        "POST",
        RoutePolicy(RouteRole.USER, rate_category="ingest", max_body_bytes=64 * _KIB),
    ),
    # Filings: destructive POSTs (longer prefix MUST come before
    # ``/api/filings``).  Bulk-delete carries a filter envelope only;
    # delete-by-ids accepts up to 500 SEC accession numbers
    # (~26 chars each + JSON overhead).
    (
        "/api/filings/delete-by-ids",
        "POST",
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=64 * _KIB),
    ),
    (
        "/api/filings/bulk-delete",
        "POST",
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=16 * _KIB),
    ),
    # Filings: DELETE verb on any sub-path (single delete + clear-all).
    (
        "/api/filings",
        "DELETE",
        RoutePolicy(RouteRole.ADMIN, rate_category="delete", max_body_bytes=1 * _KIB),
    ),
    # Filings: read tier (list + detail).
    (
        "/api/filings",
        "GET",
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # The API's description: every route and its shapes.
    (
        "/api/openapi.json",
        "GET",
        RoutePolicy(RouteRole.ADMIN, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Status snapshot.
    (
        "/api/status",
        None,
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Embedder resource introspection.  Read-tier GET with no body —
    # the 1 KiB cap defends against declared-Content-Length probes
    # against an authenticated route.
    (
        "/api/resources",
        None,
        RoutePolicy(RouteRole.USER, rate_category="general", max_body_bytes=1 * _KIB),
    ),
    # Metrics exposition (a GET without a body), for an admin or a monitoring
    # server's token (D45; a bridge until WI-6.9). 1 KiB cap defends
    # against declared-Content-Length probes; the route auth is the real
    # control. Shares the ``general`` bucket — a scraper polls on a fixed
    # cadence well under that ceiling.
    (
        "/api/metrics",
        "GET",
        RoutePolicy(
            RouteRole.ADMIN,
            rate_category="general",
            max_body_bytes=1 * _KIB,
            permission=TokenPermission.METRICS_READ,
        ),
    ),
)


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def resolve_policy(path: str, method: str) -> RoutePolicy:
    """Return the effective policy for a request.

    Unmatched paths inherit :data:`DEFAULT_POLICY` (admin only, ``general``
    rate bucket, 1 MiB body cap) — that includes any future route added before
    its policy entry lands.
    """
    return find_policy(path, method) or DEFAULT_POLICY


def find_policy(path: str, method: str) -> RoutePolicy | None:
    """The table's entry for a request, first hit wins; ``None`` if there is none."""
    for prefix, allowed_method, policy in ROUTE_POLICIES:
        if not _path_matches(path, prefix):
            continue
        if allowed_method is not None and method != allowed_method:
            continue
        return policy
    return None


def _path_matches(path: str, prefix: str) -> bool:
    """Return True if ``path`` is exactly ``prefix`` or strictly below it.

    Trailing-slash handling: ``/api/filings/`` matches the
    ``/api/filings`` entry because Starlette routes both forms to the
    same handler.  The ``+ "/"`` boundary check prevents
    ``/api/searcher`` from colliding with the ``/api/search`` entry.
    """
    if path == prefix or path == prefix + "/":
        return True
    return path.startswith(prefix + "/")


def all_rate_categories() -> Iterable[str]:
    """Audit helper: yield every non-``None`` rate category in use.

    Used by tests to confirm every category named in the table has a
    matching ``ApiSettings.rate_limit_*`` knob.
    """
    seen: set[str] = set()
    for _, _, policy in ROUTE_POLICIES:
        if policy.rate_category is not None and policy.rate_category not in seen:
            seen.add(policy.rate_category)
            yield policy.rate_category
    if DEFAULT_POLICY.rate_category is not None and DEFAULT_POLICY.rate_category not in seen:
        seen.add(DEFAULT_POLICY.rate_category)
        yield DEFAULT_POLICY.rate_category
