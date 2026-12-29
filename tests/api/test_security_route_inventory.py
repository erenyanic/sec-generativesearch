"""The route inventory: who may call each route (rule A; D28, D3).

``_REVIEWED_ROLES`` repeats the route policy table by hand, one line per route, so
opening a route takes two deliberate edits.  The sweeps then call every route the
live app has, as nobody, as a user and as an admin, and judge by the HTTP answer,
never by FastAPI's internals, which change between versions.

Until WI-2.9 the shared ``API_KEY`` and ``API_ADMIN_KEY`` are checked too; the probe at
the end holds their order: API key, session, role, admin key.
"""

from __future__ import annotations

import re

import pytest
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.api.policies import DEFAULT_POLICY, RouteRole, find_policy
from sec_generative_search.core.security import TokenPermission
from sec_generative_search.core.user_auth import AccountRole
from tests.conftest import sign_in, signed_in

_ANYONE, _USER, _ADMIN = RouteRole.ANONYMOUS, RouteRole.USER, RouteRole.ADMIN

# A new line here, and above all an ``_ANYONE``, is a security decision.
_REVIEWED_ROLES: dict[tuple[str, str], RouteRole] = {
    # The liveness probe.
    ("GET", "/api/health"): _ANYONE,
    # Signing in, and using a one-time link: each carries its own proof.
    ("POST", "/api/auth/login-params"): _ANYONE,
    ("POST", "/api/auth/login"): _ANYONE,
    ("POST", "/api/auth/enrol"): _ANYONE,
    # Signing out also clears the cookie of a session that has ended.
    ("DELETE", "/api/auth/session"): _ANYONE,
    # Its own token instead of an account, until WI-2.10 deletes it.
    ("POST", "/api/admin/demo-reset"): _ANYONE,
    # One's own account.
    ("DELETE", "/api/auth/sessions"): _USER,
    ("POST", "/api/auth/password"): _USER,
    ("GET", "/api/auth/vault"): _USER,
    ("POST", "/api/auth/vault"): _USER,
    ("POST", "/api/auth/escrow"): _USER,
    ("POST", "/api/session/edgar"): _USER,
    ("DELETE", "/api/session/edgar"): _USER,
    # One's own chat history (D10).
    ("GET", "/api/chats"): _USER,
    ("DELETE", "/api/chats"): _USER,
    ("GET", "/api/chats/{conversation_id}"): _USER,
    ("DELETE", "/api/chats/{conversation_id}"): _USER,
    ("POST", "/api/chats/{conversation_id}/turns"): _USER,
    # One's own chats that wait for a forgotten password.
    ("GET", "/api/chats/former"): _USER,
    ("DELETE", "/api/chats/former/{key_id}"): _USER,
    ("POST", "/api/chats/former/{key_id}/unlock"): _USER,
    ("GET", "/api/chats/former/{key_id}/turns"): _USER,
    ("POST", "/api/chats/former/{key_id}/turns"): _USER,
    # Search, ask, ingest, and following and cancelling one's own tasks.
    ("GET", "/api/status/"): _USER,
    ("GET", "/api/resources/gpu"): _USER,
    ("GET", "/api/filings/"): _USER,
    ("GET", "/api/filings/{accession}"): _USER,
    ("POST", "/api/search"): _USER,
    ("POST", "/api/rag/plan"): _USER,
    ("POST", "/api/rag/query"): _USER,
    ("POST", "/api/rag/stream"): _USER,
    ("POST", "/api/ingest/add"): _USER,
    ("POST", "/api/ingest/batch"): _USER,
    ("GET", "/api/ingest/tasks"): _USER,
    ("GET", "/api/ingest/tasks/{task_id}"): _USER,
    ("DELETE", "/api/ingest/tasks/{task_id}"): _USER,
    ("WEBSOCKET", "/ws/ingest/{task_id}"): _USER,
    ("GET", "/api/providers/"): _USER,
    ("GET", "/api/providers/{provider}/models"): _USER,
    ("POST", "/api/providers/validate"): _USER,
    # Installation-wide effect, or a view of the whole installation.
    ("GET", "/api/admin/users"): _ADMIN,
    ("POST", "/api/admin/users"): _ADMIN,
    ("POST", "/api/admin/users/{user_id}/disable"): _ADMIN,
    ("POST", "/api/admin/users/{user_id}/enable"): _ADMIN,
    ("POST", "/api/admin/users/{user_id}/reset-link"): _ADMIN,
    ("DELETE", "/api/admin/users/{user_id}"): _ADMIN,
    ("POST", "/api/admin/users/{user_id}/unlock"): _ADMIN,
    ("POST", "/api/admin/users/{user_id}/role"): _ADMIN,
    ("DELETE", "/api/filings/{accession}"): _ADMIN,
    ("DELETE", "/api/filings/"): _ADMIN,
    ("POST", "/api/filings/delete-by-ids"): _ADMIN,
    ("POST", "/api/filings/bulk-delete"): _ADMIN,
    ("GET", "/api/providers/health"): _ADMIN,
    ("POST", "/api/providers/catalogue/refresh"): _ADMIN,
    ("GET", "/api/metrics/"): _ADMIN,
    ("POST", "/api/admin/tokens"): _ADMIN,
    ("GET", "/api/admin/tokens"): _ADMIN,
    ("DELETE", "/api/admin/tokens/{token_id}"): _ADMIN,
}

# The routes a machine's access token opens, and with which permission (D45).  A new
# line here is a security decision; every other route ignores a token.
_REVIEWED_PERMISSIONS: dict[tuple[str, str], TokenPermission] = {
    ("GET", "/api/metrics/"): TokenPermission.METRICS_READ,
}

# Routes that check a secret of their own instead of an account (WI-2.10 empties it).
_TOKEN_ROUTES = (("POST", "/api/admin/demo-reset"),)

# So that sweeping every route never trips a limiter.
_RELAXED_RATE_LIMITS = {
    f"API_RATE_LIMIT_{bucket}": "0"
    for bucket in (
        "SEARCH",
        "INGEST",
        "DELETE",
        "GENERAL",
        "RAG",
        "VALIDATE",
        "VALIDATE_PER_SESSION",
        "SESSION",
        "LOGIN",
        "LOGIN_PER_USERNAME",
    )
}

_SWEEP_API_KEY = "sweep-shared-api-key"  # pragma: allowlist secret
_SWEEP_ADMIN_KEY = "sweep-shared-admin-key"  # pragma: allowlist secret


def _concrete_path(path: str) -> str:
    """The gate runs before path parameters are validated, so any value does."""
    return re.sub(r"\{[^}]+\}", "x", path)


def _live_routes(app) -> set[tuple[str, str]]:
    """Every route the app serves except FastAPI's own documentation pages.

    ``iter_route_contexts`` and not ``app.routes``: FastAPI keeps an included router as
    one entry there, so a sweep over it saw no route at all and passed (SV-F18).
    """
    found: set[tuple[str, str]] = set()
    for route in iter_route_contexts(app.routes):
        if route.path not in {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}:
            found |= {(method, route.path) for method in route.methods or {"WEBSOCKET"}}
    return found


def _http_routes(*roles: RouteRole) -> list[tuple[str, str]]:
    return [
        route
        for route, role in _REVIEWED_ROLES.items()
        if role in roles and route[0] != "WEBSOCKET"
    ]


# ---------------------------------------------------------------------------
# 1. Every route and its role
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.decision("D28", "D3")
class TestRouteAuthTierInventory:
    @pytest.fixture
    def sweep_app(self, api_client_factory, monkeypatch: pytest.MonkeyPatch):
        import sec_generative_search.api.routes.catalogue as catalogue

        def no_network(**_: object) -> None:
            raise AssertionError("a sweep must not reach the network")

        monkeypatch.setattr(catalogue, "refresh_overlay", no_network)
        return api_client_factory(**_RELAXED_RATE_LIMITS).app

    @staticmethod
    def _client(app) -> TestClient:
        # Past the gate a handler meets an app without its stores: any status but
        # 401 and 403 means it was reached.
        return TestClient(app, base_url="https://testserver", raise_server_exceptions=False)

    def test_every_route_has_its_reviewed_role(self, api_app) -> None:
        in_table = {}
        for method, path in _live_routes(api_app):
            policy = find_policy(_concrete_path(path), "" if method == "WEBSOCKET" else method)
            in_table[method, path] = None if policy is None else policy.role
        assert in_table == _REVIEWED_ROLES

    @pytest.mark.decision("D45")
    def test_a_token_opens_the_routes_of_its_permission_and_no_other(self, sweep_app) -> None:
        in_table = {}
        for method, path in _live_routes(sweep_app):
            policy = find_policy(_concrete_path(path), "" if method == "WEBSOCKET" else method)
            if policy is not None and policy.permission is not None:
                in_table[method, path] = policy.permission
        assert in_table == _REVIEWED_PERMISSIONS
        assert DEFAULT_POLICY.permission is None

        client = self._client(sweep_app)
        for permission in TokenPermission:
            headers = {
                "Authorization": f"Bearer {sweep_app.state.machine_tokens.plant(permission)}"
            }
            for method, path in _http_routes(_USER, _ADMIN):
                r = client.request(method, _concrete_path(path), headers=headers)
                if _REVIEWED_PERMISSIONS.get((method, path)) is permission:
                    assert r.status_code not in {401, 403}, (method, path)
                else:
                    assert (r.status_code, r.json()["error"]) == (401, "session_required"), path

    def test_no_unlisted_route_is_unauthenticated(self, sweep_app) -> None:
        """Nobody, or somebody with a made-up cookie, gets nothing but a refusal."""
        for cookie in (None, "made-up"):
            client = self._client(sweep_app)
            if cookie:
                client.cookies.set(SESSION_COOKIE_NAME, cookie)
            for method, path in _http_routes(_USER, _ADMIN):
                r = client.request(method, _concrete_path(path))
                assert (r.status_code, r.json()["error"]) == (401, "session_required"), path
                assert r.headers["cache-control"] == "no-store", path

    def test_an_admin_route_refuses_a_user(self, sweep_app) -> None:
        client = self._client(sweep_app)
        sign_in(client)
        for method, path in _http_routes(_ADMIN):
            r = client.request(method, _concrete_path(path))
            assert (r.status_code, r.json()["error"]) == (403, "admin_required"), path
            assert r.headers["cache-control"] == "no-store", path

    @pytest.mark.parametrize("role", list(AccountRole))
    def test_an_account_reaches_the_routes_of_its_role(self, sweep_app, role) -> None:
        """The other half: the gate is not simply closed.  Every answer is no-store."""
        roles = (_USER, _ADMIN) if role is AccountRole.ADMIN else (_USER,)
        for method, path in _http_routes(*roles):
            client = self._client(sweep_app)
            sign_in(client, role=role)
            r = client.request(method, _concrete_path(path))
            assert r.status_code not in {401, 403}, (method, path, r.text)
            assert r.headers["cache-control"] == "no-store", path

    def test_an_anonymous_route_asks_for_no_session(self, sweep_app) -> None:
        for method, path in _http_routes(_ANYONE):
            r = self._client(sweep_app).request(method, _concrete_path(path))
            assert r.status_code not in {403, 404, 405}, path
            assert "session_required" not in r.text, path

    def test_a_route_missing_from_the_table_needs_an_admin(self, api_app) -> None:
        @api_app.get("/api/forgotten")
        def forgotten() -> dict[str, bool]:
            return {"reached": True}

        assert DEFAULT_POLICY.role is _ADMIN
        clients = (
            self._client(api_app),
            signed_in(api_app),
            signed_in(api_app, AccountRole.ADMIN),
        )
        assert [c.get("/api/forgotten").status_code for c in clients] == [401, 403, 200]

    def test_the_liveness_probe_never_asks_the_database(self, api_app) -> None:
        class Unreachable:
            def resolve(self, _raw: str) -> None:
                raise AssertionError("the probe read a session")

        api_app.state.session_store = Unreachable()
        client = TestClient(api_app, base_url="https://testserver")
        client.cookies.set(SESSION_COOKIE_NAME, "anything")
        assert client.get("/api/health").status_code == 200

    def test_one_request_reads_the_session_once(self, api_app, monkeypatch) -> None:
        client = signed_in(api_app)
        store, asked = api_app.state.session_store, []
        resolve = store.resolve
        monkeypatch.setattr(store, "resolve", lambda raw: asked.append(1) or resolve(raw))
        for expected in (1, 2):  # and the next request asks again
            assert client.delete("/api/session/edgar").status_code == 200
            assert len(asked) == expected

    def test_token_routes_refuse_the_api_and_admin_keys(self, api_client_factory) -> None:
        """A token-gated route is 401 with no header, with both keys and for an admin."""
        client = api_client_factory(
            API_KEY=_SWEEP_API_KEY, API_ADMIN_KEY=_SWEEP_ADMIN_KEY, **_RELAXED_RATE_LIMITS
        )
        keys = {"X-API-Key": _SWEEP_API_KEY, "X-Admin-Key": _SWEEP_ADMIN_KEY}
        for method, path in _TOKEN_ROUTES:
            assert client.request(method, path).status_code == 401
            assert client.request(method, path, headers=keys).status_code == 401
            sign_in(client, role=AccountRole.ADMIN)
            assert client.request(method, path, headers=keys).status_code == 401

    def test_every_admin_route_runs_api_key_before_admin_key(self, api_client_factory) -> None:
        """Whoever lacks the API key learns nothing else: not that a session or the
        admin role is missing."""
        client = api_client_factory(
            API_KEY=_SWEEP_API_KEY, API_ADMIN_KEY=_SWEEP_ADMIN_KEY, **_RELAXED_RATE_LIMITS
        )
        for method, path in _http_routes(_USER, _ADMIN):
            r = client.request(method, _concrete_path(path))
            assert (r.status_code, r.json()["error"]) == (401, "unauthorised"), path


# ---------------------------------------------------------------------------
# 2. Live behaviour probe
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestAdminKeyOnlyProbe:
    """With both keys configured, an admin-key-only request is ``401``.

    The structural sweep proves the *wiring*; this proves the *behaviour*
    so the two cannot silently diverge. Routes chosen carry no required
    body, so the auth dependency is the only gate and the status is an
    unambiguous 401/403 (never a 422 from body validation).
    """

    _API_KEY = "shared-team-key-PROBE"  # pragma: allowlist secret
    _ADMIN_KEY = "secret-admin-key-PROBE"  # pragma: allowlist secret

    # (method, path) — body-free admin routes spanning metrics,
    # provider-health, filings, and users.
    _PROBE_ROUTES = (
        ("GET", "/api/metrics/"),
        ("GET", "/api/providers/health"),
        ("DELETE", "/api/filings/0000320193-23-000077"),
        ("POST", "/api/admin/users/some-user-id/unlock"),
    )

    @pytest.fixture
    def client(self, api_client_factory):
        return api_client_factory(API_KEY=self._API_KEY, API_ADMIN_KEY=self._ADMIN_KEY)

    @pytest.mark.parametrize(("method", "path"), _PROBE_ROUTES)
    def test_no_header_returns_401_not_403(self, client, method: str, path: str) -> None:
        # Neither header supplied.  The API tier runs first and rejects
        # with 401 — the caller must never learn the admin gate even
        # exists until they clear the read tier.  This is the case whose
        # status code *flips* (401 -> 403) if the admin gate is ever
        # ordered ahead of the API-key gate, so it is the behavioural
        # mirror of the structural ordering lock above.
        response = client.request(method, path)
        assert response.status_code == 401, (
            f"{method} {path}: no-header request must surface 401 (API tier first), "
            f"got {response.status_code}"
        )
        assert response.json()["error"] == "unauthorised"

    @pytest.mark.parametrize(("method", "path"), _PROBE_ROUTES)
    def test_admin_key_only_returns_401_not_403(self, client, method: str, path: str) -> None:
        # X-Admin-Key supplied, X-API-Key omitted.
        response = client.request(method, path, headers={"X-Admin-Key": self._ADMIN_KEY})
        assert response.status_code == 401, (
            f"{method} {path}: admin-key-only must surface 401 (API tier first), "
            f"got {response.status_code}"
        )
        assert response.json()["error"] == "unauthorised"

    @pytest.mark.parametrize(("method", "path"), _PROBE_ROUTES)
    def test_api_key_only_returns_403_admin_required(self, client, method: str, path: str) -> None:
        # X-API-Key supplied, X-Admin-Key omitted, by an admin account.
        sign_in(client, role=AccountRole.ADMIN)
        response = client.request(method, path, headers={"X-API-Key": self._API_KEY})
        assert response.status_code == 403, (
            f"{method} {path}: api-key-only must surface 403 admin_required, "
            f"got {response.status_code}"
        )
        assert response.json()["error"] == "admin_required"


# ---------------------------------------------------------------------------
# 3. Secret handling
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestConfiguredSecretNeverInResponseBody:
    """No configured infrastructure secret is ever echoed to the wire.

    A denial or validation envelope must never carry the server's
    configured ``API_KEY`` / ``API_ADMIN_KEY``, nor the wrong credential
    the caller supplied.
    """

    _API_KEY = "configured-api-key-SENTINEL-A"  # pragma: allowlist secret
    _ADMIN_KEY = "configured-admin-key-SENTINEL-B"  # pragma: allowlist secret
    _WRONG_KEY = "supplied-wrong-key-SENTINEL-C"  # pragma: allowlist secret
    _PROVIDER_KEY = "sk-supplied-provider-SENTINEL-D"  # pragma: allowlist secret
    _RESET_TOKEN = "configured-demo-reset-token-SENTINEL-E"  # pragma: allowlist secret

    @pytest.fixture
    def client(self, api_client_factory):
        return api_client_factory(
            API_KEY=self._API_KEY,
            API_ADMIN_KEY=self._ADMIN_KEY,
            API_DEMO_MODE="true",
            API_DEMO_RESET_TOKEN=self._RESET_TOKEN,
        )

    def test_no_configured_or_supplied_secret_appears_in_any_body(self, client) -> None:
        bodies: list[str] = []

        # 401: missing key on a read-tier route.
        bodies.append(client.get("/api/status/").text)
        # 401: wrong key on a read-tier route.
        bodies.append(client.get("/api/status/", headers={"X-API-Key": self._WRONG_KEY}).text)
        sign_in(client, role=AccountRole.ADMIN)
        # 403: api-key valid, admin key missing on a destructive route.
        bodies.append(
            client.delete(
                "/api/filings/0000320193-23-000077",
                headers={"X-API-Key": self._API_KEY},
            ).text
        )
        # 403: api-key valid, admin key wrong on a destructive route.
        bodies.append(
            client.delete(
                "/api/filings/0000320193-23-000077",
                headers={"X-API-Key": self._API_KEY, "X-Admin-Key": self._WRONG_KEY},
            ).text
        )
        # Validate route: a supplied provider key must never be echoed back.
        bodies.append(
            client.post(
                "/api/providers/validate",
                headers={"X-API-Key": self._API_KEY},
                json={"provider": "openai", "api_key": self._PROVIDER_KEY},
            ).text
        )

        # 401: the demo-reset route with a wrong / admin credential.
        bodies.append(
            client.post(
                "/api/admin/demo-reset", headers={"X-Demo-Reset-Token": self._WRONG_KEY}
            ).text
        )
        bodies.append(
            client.post(
                "/api/admin/demo-reset",
                headers={"X-API-Key": self._API_KEY, "X-Admin-Key": self._ADMIN_KEY},
            ).text
        )

        joined = "\n".join(bodies)
        for secret in (
            self._API_KEY,
            self._ADMIN_KEY,
            self._WRONG_KEY,
            self._PROVIDER_KEY,
            self._RESET_TOKEN,
        ):
            assert secret not in joined, f"secret leaked into a response body: {secret!r}"
