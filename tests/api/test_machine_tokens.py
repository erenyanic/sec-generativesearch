"""Access tokens for machines: what one opens, and how an admin manages them (D45; WI-2.5).

What the table keeps is tested in ``tests/database/test_machine_tokens.py``; which routes
take a token at all, in ``test_security_route_inventory.py``.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.exceptions import DatabaseUnavailableError
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.user_auth import AccountRole
from sec_generative_search.database.machine_tokens import MachineToken, MachineTokenStore
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, PostgresDatabase, enrol_account, sign_in, signed_in

pytestmark = [pytest.mark.security, pytest.mark.decision("D45")]

_METRICS = "/api/metrics/"
_TOKENS = "/api/admin/tokens"


class _OtherPermission(StrEnum):
    """A permission the metrics route does not name; the product has only one so far."""

    SOMETHING_ELSE = "something:else"


def _bearer(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"}


def _client(app: Any) -> TestClient:
    return TestClient(app, base_url="https://testserver")


@pytest.fixture(autouse=True)
def _exposition(monkeypatch: pytest.MonkeyPatch) -> None:
    """The metrics extra is optional; what the route answers with is not the subject."""

    class Metrics:
        def render_latest(self) -> tuple[str, bytes]:
            return "text/plain", b"sample 1\n"

    monkeypatch.setattr("sec_generative_search.api.routes.metrics.get_metrics", Metrics)


# ---------------------------------------------------------------------------
# What a token opens
# ---------------------------------------------------------------------------


class TestTheMetricsRoute:
    def test_a_token_reads_the_metrics(self, api_app) -> None:
        answer = _client(api_app).get(
            _METRICS, headers=_bearer(api_app.state.machine_tokens.plant())
        )
        assert (answer.status_code, answer.text) == (200, "sample 1\n")
        assert answer.headers["cache-control"] == "no-store"
        assert "set-cookie" not in answer.headers

    def test_the_scheme_is_read_in_any_case(self, api_app) -> None:
        value = api_app.state.machine_tokens.plant()
        for header in (f"bearer {value}", f"BEARER  {value} "):
            assert _client(api_app).get(_METRICS, headers={"Authorization": header}).is_success

    @pytest.mark.parametrize(
        "header",
        [b"Bearer", b"Bearer ", b"Bearer secgs_made-up", b"Bearer secgs_\xff\xfe", b"Bearer a b"],
    )
    def test_a_token_that_is_not_in_force_is_refused(self, api_app, header: bytes) -> None:
        answer = _client(api_app).get(_METRICS, headers={"Authorization": header})
        assert (answer.status_code, answer.json()["error"]) == (401, "invalid_token")
        assert answer.headers["www-authenticate"].startswith("Bearer")
        assert "made-up" not in answer.text

    def test_a_token_with_another_permission_is_refused(self, api_app) -> None:
        value = api_app.state.machine_tokens.plant(_OtherPermission.SOMETHING_ELSE)
        answer = _client(api_app).get(_METRICS, headers=_bearer(value))
        assert (answer.status_code, answer.json()["error"]) == (403, "permission_required")

    def test_a_wrong_token_is_not_saved_by_an_admins_cookie(self, admin_client) -> None:
        assert admin_client.get(_METRICS).status_code == 200
        assert admin_client.get(_METRICS, headers=_bearer("secgs_no")).status_code == 401

    def test_another_scheme_leaves_the_session_to_decide(self, admin_client, api_client) -> None:
        """A company's own proxy may ask for a Basic sign-in of its own."""
        headers = {"Authorization": "Basic dTpw"}
        assert admin_client.get(_METRICS, headers=headers).status_code == 200
        assert api_client.get(_METRICS, headers=headers).status_code == 401

    def test_only_reading_is_open(self, api_app) -> None:
        headers = _bearer(api_app.state.machine_tokens.plant())
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            assert _client(api_app).request(method, _METRICS, headers=headers).status_code == 405


class TestBesideTheSharedKeys:
    """Until WI-2.9.  The keys are people's; a machine has its token and nothing else."""

    _KEYS = {"X-API-Key": "shared-key", "X-Admin-Key": "shared-admin"}  # noqa: RUF012

    @pytest.fixture
    def app(self, api_client_factory) -> FastAPI:
        return api_client_factory(
            API_KEY="shared-key",  # pragma: allowlist secret
            API_ADMIN_KEY="shared-admin",  # pragma: allowlist secret
        ).app

    def test_the_token_alone_is_enough(self, app) -> None:
        headers = _bearer(app.state.machine_tokens.plant())
        assert _client(app).get(_METRICS, headers=headers).status_code == 200

    def test_the_keys_alone_are_not(self, app) -> None:
        answer = _client(app).get(_METRICS, headers=self._KEYS)
        assert (answer.status_code, answer.json()["error"]) == (401, "session_required")

    def test_a_wrong_token_with_the_keys_is_refused(self, app) -> None:
        headers = self._KEYS | _bearer("secgs_no")
        assert _client(app).get(_METRICS, headers=headers).status_code == 401

    def test_a_token_does_not_replace_the_keys_anywhere_else(self, app) -> None:
        client = _client(app)
        sign_in(client, role=AccountRole.ADMIN)
        answer = client.get(_TOKENS, headers=_bearer(app.state.machine_tokens.plant()))
        assert (answer.status_code, answer.json()["error"]) == (401, "unauthorised")


class TestItIsNoSession:
    def test_it_signs_nobody_in(self, api_app) -> None:
        value = api_app.state.machine_tokens.plant()
        client = _client(api_app)
        client.cookies.set(SESSION_COOKIE_NAME, value)
        for path in (_METRICS, "/api/status/", _TOKENS):
            answer = client.get(path)
            assert (answer.status_code, answer.json()["error"]) == (401, "session_required"), path

    def test_a_route_without_a_permission_never_looks_it_up(self, api_app, monkeypatch) -> None:
        def looked_up(_value: str) -> None:
            raise AssertionError("a route that takes no token read one")

        monkeypatch.setattr(api_app.state.machine_tokens, "resolve", looked_up)
        assert _client(api_app).get("/api/health", headers=_bearer("secgs_x")).status_code == 200
        assert _client(api_app).get("/api/status/", headers=_bearer("secgs_x")).status_code == 401
        # A signed-in person is not refused for a header that means nothing here.
        answer = signed_in(api_app).delete("/api/session/edgar", headers=_bearer("secgs_x"))
        assert answer.status_code == 200


@pytest.mark.decision("D4", "D25")
class TestItsLimit:
    def test_each_token_has_its_own_like_an_account(self, api_client_factory) -> None:
        app = api_client_factory(API_RATE_LIMIT_GENERAL="2").app
        tokens = app.state.machine_tokens
        one, two = _bearer(tokens.plant()), _bearer(tokens.plant())
        client = _client(app)
        answers = [client.get(_METRICS, headers=one) for _ in range(3)]
        assert [a.status_code for a in answers] == [200, 200, 429]
        assert int(answers[2].headers["Retry-After"]) > 0
        assert client.get(_METRICS, headers=two).status_code == 200
        # Account 1 and token 1 are not the same subject.
        assert signed_in(app, AccountRole.ADMIN, user_id=1).get(_METRICS).status_code == 200

    def test_a_token_that_is_not_in_force_counts_nothing(self, api_app) -> None:
        _client(api_app).get(_METRICS, headers=_bearer("secgs_no"))
        assert not api_app.state.rate_counters.counts

    def test_it_is_looked_up_once_in_the_checks_threads(self, api_app, monkeypatch) -> None:
        tokens, seen = api_app.state.machine_tokens, []
        headers = _bearer(tokens.plant())
        resolve = tokens.resolve

        def traced(value: str) -> MachineToken | None:
            seen.append(threading.current_thread().name.partition("_")[0])
            return resolve(value)

        monkeypatch.setattr(tokens, "resolve", traced)
        assert _client(api_app).get(_METRICS, headers=headers).status_code == 200
        assert seen == ["request-check"]


@pytest.mark.decision("D74")
def test_an_outage_is_503_and_never_an_invalid_token(api_app, monkeypatch) -> None:
    def down(_value: str) -> None:
        raise DatabaseUnavailableError("x", details="SQLSTATE none (PoolTimeout).")

    monkeypatch.setattr(api_app.state.machine_tokens, "resolve", down)
    answer = _client(api_app).get(_METRICS, headers=_bearer("secgs_x"))
    assert (answer.status_code, answer.json()["error"]) == (503, "database_unavailable")
    assert answer.headers["Retry-After"] == "5"


# ---------------------------------------------------------------------------
# Managing tokens, on the real stores
# ---------------------------------------------------------------------------


@pytest.fixture
def app(
    tmp_path: Path,
    clean_env: pytest.MonkeyPatch,
    app_pool: PostgresPool,
    empty_tables: PostgresDatabase,
) -> Iterator[FastAPI]:
    from sec_generative_search.api.app import create_app

    clean_env.chdir(tmp_path)
    clean_env.setenv("API_AUTH_PEPPER", "pepper-not-a-secret")
    reload_settings()
    app, registry = create_app(), MetadataRegistry(app_pool)
    app.state.session_store = SessionStore(registry)
    app.state.machine_tokens = MachineTokenStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.user_store = UserStore(registry, key_ring=KEY_RING)
    yield app
    reload_settings()


def _signed_in(app: FastAPI, username: str, role: AccountRole) -> TestClient:
    user_id = enrol_account(app.state.user_store, username=username, role=role)
    client = _client(app)
    client.cookies.set(SESSION_COOKIE_NAME, app.state.session_store.create(user_id))
    return client


@pytest.fixture
def admin(app: FastAPI) -> TestClient:
    return _signed_in(app, "root", AccountRole.ADMIN)


def _make(admin: TestClient, name: str = "prometheus", **more: object) -> dict[str, Any]:
    answer = admin.post(_TOKENS, json={"name": name, "permission": "metrics:read", **more})
    assert answer.status_code == 201, answer.text
    assert answer.headers["cache-control"] == "no-store"
    return answer.json()


class TestManaging:
    def test_made_used_listed_revoked_and_refused(self, app: FastAPI, admin: TestClient) -> None:
        made = _make(admin)
        assert made["expires_at"] is None
        machine, headers = _client(app), _bearer(made["token"])
        assert machine.get(_METRICS, headers=headers).status_code == 200

        listed = admin.get(_TOKENS)
        (row,) = listed.json()["tokens"]
        assert (row["name"], row["permission"], row["created_by"]) == (
            "prometheus",
            "metrics:read",
            "root",
        )
        assert row["last_used_at"] is not None and row["revoked_at"] is None
        # Shown once: no later answer holds the token, whole or hashed.
        assert made["token"] not in listed.text
        assert not {"token", "token_hash"} & set(row)

        for _ in range(2):
            answer = admin.delete(f"{_TOKENS}/{made['id']}")
            assert answer.json() == {"revoked": True, "token_id": made["id"]}
        refused = machine.get(_METRICS, headers=headers)
        assert (refused.status_code, refused.json()["error"]) == (401, "invalid_token")
        assert admin.get(_TOKENS).json()["tokens"][0]["revoked_at"] is not None

    def test_an_expired_token_is_refused(self, app: FastAPI, admin: TestClient) -> None:
        made = _make(admin, expires_in_days=30)
        assert made["expires_at"] > made["created_at"]
        machine, headers = _client(app), _bearer(made["token"])
        assert machine.get(_METRICS, headers=headers).status_code == 200
        resolve = app.state.machine_tokens.resolve
        later = datetime.fromisoformat(made["expires_at"]) + timedelta(seconds=1)
        app.state.machine_tokens.resolve = lambda value: resolve(value, now=later)
        assert machine.get(_METRICS, headers=headers).status_code == 401

    def test_a_user_and_a_machine_cannot_manage_tokens(
        self, app: FastAPI, admin: TestClient
    ) -> None:
        made = _make(admin)
        user = _signed_in(app, "alice", AccountRole.USER)
        machine = _client(app)
        machine.headers.update(_bearer(made["token"]))
        body = {"name": "mine", "permission": "metrics:read"}
        for client, status in ((user, 403), (machine, 401)):
            assert client.post(_TOKENS, json=body).status_code == status
            assert client.get(_TOKENS).status_code == status
            assert client.delete(f"{_TOKENS}/{made['id']}").status_code == status
        assert [t["name"] for t in admin.get(_TOKENS).json()["tokens"]] == ["prometheus"]

    def test_a_name_in_force_is_taken(self, admin: TestClient) -> None:
        made = _make(admin)
        again = admin.post(_TOKENS, json={"name": "prometheus", "permission": "metrics:read"})
        assert (again.status_code, again.json()["error"]) == (409, "token_name_taken")
        admin.delete(f"{_TOKENS}/{made['id']}")
        assert _make(admin)["id"] != made["id"]

    @pytest.mark.parametrize(
        "body",
        [
            {"name": "x"},
            {"name": "x", "permission": "metrics:write"},
            {"name": "x", "permission": ["metrics:read"]},
            {"name": "", "permission": "metrics:read"},
            {"name": "a\nb", "permission": "metrics:read"},
            {"name": "ends-in-a-newline\n", "permission": "metrics:read"},
            {"name": "x" * 65, "permission": "metrics:read"},
            {"name": "x", "permission": "metrics:read", "expires_in_days": 0},
            {"name": "x", "permission": "metrics:read", "created_by": 7},
        ],
    )
    def test_a_malformed_request_makes_nothing(self, admin: TestClient, body) -> None:
        assert admin.post(_TOKENS, json=body).status_code == 422
        assert admin.get(_TOKENS).json() == {"tokens": []}

    @pytest.mark.parametrize("token_id", [999, 2**70])
    def test_revoking_a_token_that_never_was(self, admin: TestClient, token_id: int) -> None:
        answer = admin.delete(f"{_TOKENS}/{token_id}")
        assert (answer.status_code, answer.json()["error"]) == (404, "token_not_found")

    def test_another_sites_page_cannot_make_one(self, admin: TestClient) -> None:
        body = {"name": "x", "permission": "metrics:read"}
        foreign = {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}
        assert admin.post(_TOKENS, json=body, headers=foreign).status_code == 403
        assert admin.get(_TOKENS).json() == {"tokens": []}

    def test_no_log_line_holds_a_token(
        self, app: FastAPI, admin: TestClient, caplog: pytest.LogCaptureFixture, monkeypatch
    ) -> None:
        monkeypatch.setattr(logging.getLogger(LOGGER_NAME), "propagate", True)
        with caplog.at_level(logging.DEBUG):
            made = _make(admin)
            machine, headers = _client(app), _bearer(made["token"])
            machine.get(_METRICS, headers=headers)
            admin.delete(f"{_TOKENS}/{made['id']}")
            machine.get(_METRICS, headers=headers)
        for line in ("machine_token_create", "machine_token_revoke", "machine_token_denied"):
            assert line in caplog.text
        secret = made["token"].removeprefix("secgs_")
        assert not [i for i in range(len(secret) - 5) if secret[i : i + 6] in caplog.text]
