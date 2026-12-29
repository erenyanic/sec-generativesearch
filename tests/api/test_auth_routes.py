"""Security tests for the user-tier auth surface.

Coverage:

- ``POST /api/auth/login-params`` returns identical shapes (and the
  same bytes across calls) for real and unknown usernames so the
  decoy envelope is the load-bearing username-enumeration defence.
- ``POST /api/auth/login`` collapses every failure mode (unknown user,
  wrong proof, locked account) into the same opaque ``401`` envelope
  — the wire never distinguishes the cases even though the audit log
  does.
- Per-username sliding window rejects bursts even when per-IP is
  disabled (proves the gate is independent of the middleware bucket).
- Successful login mints a session cookie carrying the HttpOnly /
  Secure / SameSite=Strict attribute trio, mirrors the established
  ``POST /api/session`` contract.
- ``POST /api/auth/enrol`` happy path + token replay + signature
  tampering.
- ``POST /api/auth/vault`` requires an active session and rejects
  malformed IVs / oversize ciphertexts.

The fixtures build a fresh FastAPI app per test and attach a real
:class:`UserStore` on PostgreSQL (``app_pool``; the tests skip without a
throwaway server) plus the per-username sliding window onto
``app.state``.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import secrets
from collections.abc import Iterator
from http.cookies import SimpleCookie
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.edgar_identity import (
    EdgarIdentity,
    InMemorySessionEdgarIdentityStore,
)
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.security import (
    ChatHistoryMode,
    mask_secret,
    session_key,
    session_reference,
)
from sec_generative_search.core.user_auth import (
    SALT_BYTES,
    AccountRole,
    mint_enrolment_token,
)
from sec_generative_search.core.vault_formats import RecoveryPublicKey
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import (
    KEY_RING,
    LOCKED_KEY,
    PostgresDatabase,
    enrol_account,
    use_link,
    vault_blob,
)

_PEPPER = "pepper-not-a-secret"


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


@pytest.fixture
def auth_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Reset settings + chdir + configure the pepper."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chroma").mkdir()
    for key in list(os.environ.keys()):
        if key.startswith(("API_", "DB_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("API_AUTH_PEPPER", _PEPPER)
    monkeypatch.setenv("DB_CHROMA_PATH", "./chroma")
    # No limit per address, so tests reach the one per username first.
    monkeypatch.setenv("API_RATE_LIMIT_LOGIN", "0")
    reload_settings()
    yield
    reload_settings()


@pytest.fixture
def auth_app(auth_env: None, app_pool: PostgresPool, empty_tables: PostgresDatabase):
    from sec_generative_search.api.app import create_app

    app = create_app()

    # The registry on the module's PostgreSQL database, its tables emptied.
    registry = MetadataRegistry(app_pool)

    user_store = UserStore(registry, key_ring=KEY_RING)

    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    app.state.encrypted_credential_store = None
    app.state.user_store = user_store

    yield app


@pytest.fixture
def auth_client(auth_app) -> Iterator[TestClient]:
    yield TestClient(auth_app, base_url="https://testserver")


def _enrol_user(
    auth_app,
    *,
    username: str = "alice",
    auth_proof: bytes = b"a" * 32,
) -> int:
    store: UserStore = auth_app.state.user_store
    return enrol_account(store, username=username, auth_proof=auth_proof)


# ---------------------------------------------------------------------------
# POST /api/auth/login-params — decoy salt enumeration defence
# ---------------------------------------------------------------------------


def _params(client: TestClient, username: str):
    return client.post("/api/auth/login-params", json={"username": username})


@pytest.mark.security
class TestLoginParamsDecoy:
    @pytest.mark.decision("D83")
    def test_the_username_travels_in_the_body_only(self, auth_client: TestClient) -> None:
        """SV-F17: access logs record the address of every request."""
        old = auth_client.get("/api/auth/login-params", params={"username": "alice"})
        assert old.status_code == 405
        in_query = auth_client.post("/api/auth/login-params", params={"username": "alice"})
        assert in_query.status_code == 422
        assert "alice" not in in_query.text

    def test_a_name_no_account_can_have_gets_a_decoy_too(self, auth_client: TestClient) -> None:
        for name in ("", "__probe__", "with space", "a" * 200):
            response = _params(auth_client, name)
            assert (response.status_code, len(response.json()["salt_m"])) == (200, 22), name

    def test_known_user_returns_real_salt(self, auth_app, auth_client: TestClient) -> None:
        user_id = _enrol_user(auth_app)  # noqa: F841
        response = _params(auth_client, "alice")
        assert response.status_code == 200
        body = response.json()
        # The real salt is b"s" * 16, base64url-encoded.
        assert body["salt_m"] == _b64(b"s" * SALT_BYTES)
        assert body["kdf_algo"] == "pbkdf2-sha256"
        assert body["pbkdf2_iterations"] == 600_000

    def test_unknown_user_returns_decoy_salt(self, auth_client: TestClient) -> None:
        response = _params(auth_client, "mallory")
        assert response.status_code == 200
        body = response.json()
        # Decoy is 16 bytes — base64url 22 chars (no padding).
        assert len(body["salt_m"]) >= 22
        assert body["kdf_algo"] == "pbkdf2-sha256"

    def test_decoy_salt_is_deterministic_across_calls(self, auth_client: TestClient) -> None:
        """Load-bearing for enumeration defence: an attacker who hits the
        endpoint twice with the same unknown username must see the same
        salt. A varying decoy would give 'no such user' away in one
        round-trip."""
        first = _params(auth_client, "mallory").json()
        second = _params(auth_client, "mallory").json()
        assert first["salt_m"] == second["salt_m"]

    def test_decoy_distinct_per_username(self, auth_client: TestClient) -> None:
        a = _params(auth_client, "mallory").json()
        b = _params(auth_client, "eve").json()
        assert a["salt_m"] != b["salt_m"]

    def test_real_and_decoy_response_shapes_are_identical(
        self, auth_app, auth_client: TestClient
    ) -> None:
        """The unknown and real branches must serialise to the same keys
        — otherwise a wire observer can fingerprint registration state
        even without comparing salt bytes."""
        _enrol_user(auth_app)
        real = _params(auth_client, "alice").json()
        decoy = _params(auth_client, "ghost").json()
        assert set(real.keys()) == set(decoy.keys())

    def test_response_carries_no_store_cache_header(self, auth_client: TestClient) -> None:
        """A cached real salt is a privacy regression — the response
        must explicitly opt out of upstream caching."""
        response = _params(auth_client, "alice")
        assert response.headers["Cache-Control"] == "no-store"


# ---------------------------------------------------------------------------
# POST /api/auth/login — opaque failures + lockout
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestLoginOpaqueFailure:
    def test_login_success_mints_session_cookie(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        response = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["username"] == "alice"
        assert body["ciphertext_vault"] == _b64(vault_blob(b"ct-initial"))
        assert body["locked_data_key"] == _b64(LOCKED_KEY)
        # Cookie must carry HttpOnly + Secure + SameSite=Strict.
        cookie = response.headers["set-cookie"].lower()
        assert "httponly" in cookie
        assert "secure" in cookie
        assert "samesite=strict" in cookie

    def test_unknown_user_returns_opaque_401(self, auth_client: TestClient) -> None:
        response = auth_client.post(
            "/api/auth/login",
            json={"username": "ghost", "auth_proof": _b64(b"p" * 32)},
        )
        assert response.status_code == 401
        body = response.json()
        assert body["error"] == "login_refused"
        # The error must NOT distinguish the failure mode.
        assert "unknown" not in body["message"].lower()
        assert "no such" not in body["message"].lower()

    def test_wrong_proof_returns_same_envelope(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        unknown = auth_client.post(
            "/api/auth/login",
            json={"username": "ghost", "auth_proof": _b64(b"q" * 32)},
        ).json()
        wrong = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"q" * 32)},
        ).json()
        # The opaque-failure contract: response bodies must match shape +
        # content so the wire never distinguishes the cases.
        assert unknown["error"] == wrong["error"] == "login_refused"
        assert unknown["message"] == wrong["message"]

    def test_response_never_echoes_auth_proof(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        proof = b"super-secret-proof" + b"x" * 14
        response = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(proof)},
        )
        assert "super-secret-proof" not in response.text


@pytest.mark.security
class TestLoginPerUsernameRateLimit:
    def test_burst_per_username_returns_429(self, auth_app, auth_client: TestClient) -> None:
        """Three failed attempts in quick succession fit; the fourth must
        be rate-limited by the per-username limit."""
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        # The default is 3 a minute.
        for _ in range(3):
            r = auth_client.post(
                "/api/auth/login",
                json={"username": "alice", "auth_proof": _b64(b"q" * 32)},
            )
            assert r.status_code == 401
        # Fourth must hit the per-username bucket → 429.
        r4 = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"q" * 32)},
        )
        assert r4.status_code == 429
        assert r4.json()["details"]["category"] == "login"
        assert "Retry-After" in r4.headers

    @pytest.mark.decision("D1", "D4")
    def test_a_username_is_the_same_account_in_any_case(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _login_as_alice(auth_app, auth_client)

        def salt(name: str) -> str:
            answer = _params(auth_client, name)
            return answer.json()["salt_m"]

        assert salt("ALICE") == salt("alice")
        # The decoy too: a difference would show which names exist.
        assert salt("NoBody@Example.com") == salt("nobody@example.com")
        # One counter per account, however the name is typed.
        body = {"auth_proof": _b64(b"w" * 32)}
        codes = [
            auth_client.post("/api/auth/login", json={"username": name, **body}).status_code
            for name in ("alice", "Alice", "aLice", "ALICE")
        ]
        assert codes == [401, 401, 401, 429]

    def test_per_username_bucket_keyed_per_username(
        self, auth_app, auth_client: TestClient
    ) -> None:
        """A different username must NOT inherit Alice's bucket — the
        per-username window must isolate per-key."""
        _enrol_user(auth_app, username="alice", auth_proof=b"p" * 32)
        _enrol_user(auth_app, username="bob", auth_proof=b"p" * 32)
        # Burn Alice's bucket.
        for _ in range(3):
            auth_client.post(
                "/api/auth/login",
                json={"username": "alice", "auth_proof": _b64(b"q" * 32)},
            )
        # Bob still gets the full bucket.
        r = auth_client.post(
            "/api/auth/login",
            json={"username": "bob", "auth_proof": _b64(b"p" * 32)},
        )
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# POST /api/auth/enrol — happy path + token replay + tamper
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestEnrolmentRoute:
    def test_enrolment_happy_path(self, auth_app, auth_client: TestClient) -> None:
        token = auth_app.state.user_store.invite("alice", AccountRole.USER).token
        body = {
            "token": token,
            "salt_m": _b64(b"s" * SALT_BYTES),
            "auth_proof": _b64(b"p" * 32),
            "ciphertext_vault": _b64(vault_blob(b"ct")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 600_000,
        }
        response = auth_client.post("/api/auth/enrol", json=body)
        assert response.status_code == 201
        assert response.headers["Cache-Control"] == "no-store"
        assert response.json()["enrolled"] is True

    @pytest.mark.decision("D4")
    def test_weaker_stretching_than_the_browsers_is_refused(
        self, auth_app, auth_client: TestClient
    ) -> None:
        """Only a modified client sends less than 600,000 rounds (G-1.8 b)."""
        body = {
            "token": auth_app.state.user_store.invite("alice", AccountRole.USER).token,
            "salt_m": _b64(b"s" * SALT_BYTES),
            "auth_proof": _b64(b"p" * 32),
            "ciphertext_vault": _b64(vault_blob(b"ct")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 599_999,
        }
        assert auth_client.post("/api/auth/enrol", json=body).status_code == 422
        body["pbkdf2_iterations"] = 600_000
        assert auth_client.post("/api/auth/enrol", json=body).status_code == 201
        body = {"auth_proof_old": body["auth_proof"], "auth_proof_new": _b64(b"n" * 32), **body}
        del body["token"], body["auth_proof"], body["ciphertext_vault"]
        login = {"username": "alice", "auth_proof": body["auth_proof_old"]}
        assert auth_client.post("/api/auth/login", json=login).status_code == 200
        weak = {**body, "pbkdf2_iterations": 599_999}
        assert auth_client.post("/api/auth/password", json=weak).status_code == 422
        assert auth_client.post("/api/auth/password", json=body).status_code == 200

    def test_tampered_token_rejected(self, auth_client: TestClient) -> None:
        token = mint_enrolment_token("alice", "different-pepper", role=AccountRole.USER)
        body = {
            "token": token,
            "salt_m": _b64(b"s" * SALT_BYTES),
            "auth_proof": _b64(b"p" * 32),
            "ciphertext_vault": _b64(vault_blob(b"ct")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 600_000,
        }
        response = auth_client.post("/api/auth/enrol", json=body)
        assert response.status_code == 401
        assert response.json()["error"] == "enrolment_token_invalid"

    def test_replay_after_completion_is_409(self, auth_app, auth_client: TestClient) -> None:
        token = auth_app.state.user_store.invite("alice", AccountRole.USER).token
        body = {
            "token": token,
            "salt_m": _b64(b"s" * SALT_BYTES),
            "auth_proof": _b64(b"p" * 32),
            "ciphertext_vault": _b64(vault_blob(b"ct")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 600_000,
        }
        first = auth_client.post("/api/auth/enrol", json=body)
        assert first.status_code == 201
        # Replay the same token (and same body) — must hit the
        # username-exists branch.
        second = auth_client.post("/api/auth/enrol", json=body)
        assert second.status_code == 409
        assert second.json()["error"] == "enrolment_already_completed"

    @pytest.mark.decision("D1")
    def test_a_signed_link_that_is_not_pending_is_refused(
        self, auth_app, auth_client: TestClient
    ) -> None:
        """A good signature is not enough: the server must be waiting for this link."""
        store: UserStore = auth_app.state.user_store
        replaced = store.invite("alice", AccountRole.ADMIN).token
        store.invite("alice", AccountRole.USER)
        never_stored = mint_enrolment_token("mallory", _PEPPER, role=AccountRole.ADMIN)
        for token in (replaced, never_stored):
            response = auth_client.post(
                "/api/auth/enrol",
                json={
                    "token": token,
                    "salt_m": _b64(b"s" * SALT_BYTES),
                    "auth_proof": _b64(b"p" * 32),
                    "ciphertext_vault": _b64(vault_blob(b"ct")),
                    "locked_data_key": _b64(LOCKED_KEY),
                    "kdf_algo": "pbkdf2-sha256",
                    "pbkdf2_iterations": 600_000,
                },
            )
            assert response.status_code == 401
            assert response.json()["error"] == "enrolment_token_invalid"
        assert store.count() == 0

    @pytest.mark.decision("D11")
    def test_an_account_without_a_password_looks_unknown(
        self, auth_app, auth_client: TestClient
    ) -> None:
        decoy = _params(auth_client, "sso").json()
        with auth_app.state.registry.pool.connection() as conn:
            conn.execute("INSERT INTO users (username, role) VALUES ('sso', 'user')")
        assert _params(auth_client, "sso").json() == decoy

    def test_invalid_base64_payload_rejected(self, auth_client: TestClient) -> None:
        """Pydantic length bounds defend the encoded width; the route
        adds a defence-in-depth check on the *decoded* width to refuse
        an attacker who base64-encodes the wrong number of bytes."""
        token = mint_enrolment_token("alice", _PEPPER, role=AccountRole.USER)
        body = {
            "token": token,
            "salt_m": _b64(b"s" * 10),  # decodes to 10 bytes — wrong width
            "auth_proof": _b64(b"p" * 32),
            "ciphertext_vault": _b64(vault_blob(b"ct")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 600_000,
        }
        response = auth_client.post("/api/auth/enrol", json=body)
        # Either Pydantic's length pattern catches it (422) or the
        # route's decoder catches it (400). Both are valid refusals;
        # both must reject the payload.
        assert response.status_code in {400, 422}


# ---------------------------------------------------------------------------
# POST /api/auth/vault — authenticated re-upload
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestVaultUpdate:
    def _login(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        r = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert r.status_code == 200

    def test_unauthenticated_call_rejected(self, auth_client: TestClient) -> None:
        response = auth_client.post(
            "/api/auth/vault",
            json={
                "ciphertext_vault": _b64(vault_blob(b"new-ct")),
                "replaces": _b64(b"i" * 12),
            },
        )
        assert response.status_code == 401
        assert response.json()["error"] == "session_required"

    def test_authenticated_round_trip(self, auth_app, auth_client: TestClient) -> None:
        self._login(auth_app, auth_client)
        response = auth_client.post(
            "/api/auth/vault",
            json={
                "ciphertext_vault": _b64(vault_blob(b"updated-ciphertext")),
                "replaces": _b64(b"i" * 12),
            },
        )
        assert response.status_code == 200
        assert response.json()["updated"] is True
        # The next login (rotated session) must return the updated blob.
        r = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert r.json()["ciphertext_vault"] == _b64(vault_blob(b"updated-ciphertext"))

    def test_wrong_iv_length_rejected(self, auth_app, auth_client: TestClient) -> None:
        self._login(auth_app, auth_client)
        # An 8-byte IV decodes valid base64 but the route enforces
        # exactly 12 bytes (AES-GCM requirement).
        response = auth_client.post(
            "/api/auth/vault",
            json={
                "ciphertext_vault": _b64(vault_blob(b"updated-ciphertext")),
                "replaces": _b64(b"\x00" * 8),
            },
        )
        # Pydantic locks the encoded length; if a string passes Pydantic
        # but the byte width is wrong, the decoder catches it.
        assert response.status_code in {400, 422}

    @pytest.mark.decision("D8")
    def test_a_change_made_from_an_older_vault_is_refused(
        self, auth_app, auth_client: TestClient
    ) -> None:
        self._login(auth_app, auth_client)
        first, second = (vault_blob(x, nonce=x * 12) for x in (b"1", b"2"))
        body = {"ciphertext_vault": _b64(first), "replaces": _b64(b"i" * 12)}
        assert auth_client.post("/api/auth/vault", json=body).status_code == 200
        body = {"ciphertext_vault": _b64(second), "replaces": _b64(b"i" * 12)}
        refused = auth_client.post("/api/auth/vault", json=body)
        assert (refused.status_code, refused.json()["error"]) == (409, "vault_changed")
        assert auth_client.get("/api/auth/vault").json()["ciphertext_vault"] == _b64(first)

    @pytest.mark.decision("D11", "D115")
    def test_a_blob_in_an_unknown_format_is_refused(
        self, auth_app, auth_client: TestClient
    ) -> None:
        self._login(auth_app, auth_client)
        body = {"ciphertext_vault": _b64(b"\x02" + b"v" * 40), "replaces": _b64(b"i" * 12)}
        refused = auth_client.post("/api/auth/vault", json=body)
        assert (refused.status_code, refused.json()["error"]) == (400, "invalid_payload")
        body = {**_password_body(b"p" * 32, b"n" * 32), "locked_data_key": _b64(b"\x02" * 61)}
        refused = auth_client.post("/api/auth/password", json=body)
        assert (refused.status_code, refused.json()["error"]) == (400, "invalid_payload")
        assert _signed_in(auth_client)


# ---------------------------------------------------------------------------
# DELETE /api/auth/session — sign-out clears session_id binding
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestSignOut:
    def test_signout_drops_the_session_user_binding(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        login = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        jar = SimpleCookie()
        jar.load(login.headers["set-cookie"])
        session_id = jar[SESSION_COOKIE_NAME].value
        store: SessionStore = auth_app.state.session_store
        # The binding must be resident first (non-vacuity).
        assert store.resolve(session_id) is not None
        r = auth_client.delete("/api/auth/session")
        assert r.status_code == 200
        assert r.json()["cleared"] is True
        assert store.resolve(session_id) is None

    def test_signout_without_session_is_idempotent(self, auth_client: TestClient) -> None:
        r = auth_client.delete("/api/auth/session")
        assert r.status_code == 200
        assert r.json()["cleared"] is False


# ---------------------------------------------------------------------------
# session → user binding lives in the session store and dies with it (F18)
# ---------------------------------------------------------------------------


def _minted_session_id(response) -> str:
    """Read the freshly minted id out of the response ``Set-Cookie``."""
    jar = SimpleCookie()
    jar.load(response.headers["set-cookie"])
    return jar[SESSION_COOKIE_NAME].value


def _login_as_alice(auth_app, auth_client: TestClient) -> str:
    _enrol_user(auth_app, auth_proof=b"p" * 32)
    response = auth_client.post(
        "/api/auth/login",
        json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
    )
    assert response.status_code == 200
    return _minted_session_id(response)


def _vault_update_as(auth_client: TestClient, session_id: str) -> int:
    """Replay ``session_id`` alone against the proof-less vault write."""
    auth_client.cookies.clear()
    auth_client.cookies.set(SESSION_COOKIE_NAME, session_id)
    response = auth_client.post(
        "/api/auth/vault",
        json={"ciphertext_vault": _b64(vault_blob(b"ct")), "replaces": _b64(b"i" * 12)},
    )
    return response.status_code


@pytest.mark.security
class TestSessionUserBindingLockstep:
    """Every seam that revokes or rotates a ``session_id`` drops its user binding.

    ``POST /api/auth/vault`` authorises on the session alone (no proof), so a
    session that outlives its end lets a replayed cookie overwrite that
    user's vault.
    """

    def test_bound_session_can_update_the_vault(self, auth_app, auth_client: TestClient) -> None:
        # Non-vacuity control for the replays below.
        session_id = _login_as_alice(auth_app, auth_client)
        assert _vault_update_as(auth_client, session_id) == 200

    def test_sign_out_unbinds_the_user(self, auth_app, auth_client: TestClient) -> None:
        session_id = _login_as_alice(auth_app, auth_client)
        response = auth_client.delete("/api/auth/session")
        assert response.json() == {"cleared": True}
        assert _vault_update_as(auth_client, session_id) == 401

    def test_login_rotation_unbinds_the_prior_session(
        self, auth_app, auth_client: TestClient
    ) -> None:
        session_id = _login_as_alice(auth_app, auth_client)
        again = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert again.status_code == 200
        assert _vault_update_as(auth_client, session_id) == 401

    def test_deleted_user_binding_is_dropped(self, auth_app, auth_client: TestClient) -> None:
        session_id = _login_as_alice(auth_app, auth_client)
        user_store: UserStore = auth_app.state.user_store
        session = auth_app.state.session_store.resolve(session_id)
        assert user_store.delete_user(session.user_id) is True
        assert _vault_update_as(auth_client, session_id) == 401
        assert auth_app.state.session_store.resolve(session_id) is None


# ---------------------------------------------------------------------------
# 503 user-tier-disabled envelope when UserStore is not configured
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestUserTierDisabled:
    def test_login_without_user_store_returns_503(self, auth_app, auth_client: TestClient) -> None:
        auth_app.state.user_store = None
        r = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert r.status_code == 503
        assert r.json()["error"] == "user_tier_disabled"

    def test_enrol_without_user_store_returns_503(self, auth_app, auth_client: TestClient) -> None:
        auth_app.state.user_store = None
        token = mint_enrolment_token("alice", _PEPPER, role=AccountRole.USER)
        r = auth_client.post(
            "/api/auth/enrol",
            json={
                "token": token,
                "salt_m": _b64(b"s" * SALT_BYTES),
                "auth_proof": _b64(b"p" * 32),
                "ciphertext_vault": _b64(vault_blob(b"ct")),
                "locked_data_key": _b64(LOCKED_KEY),
                "kdf_algo": "pbkdf2-sha256",
                "pbkdf2_iterations": 600_000,
            },
        )
        assert r.status_code == 503
        assert r.json()["error"] == "user_tier_disabled"


# ---------------------------------------------------------------------------
# EDGAR-identity lockstep on the user-tier session seams (L1)
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestEdgarIdentityLockstep:
    """The user-tier router must clear EDGAR identity with the session.

    Documented invariant (D2, D18): *session
    rotation and logout MUST clear EDGAR identity in lockstep with
    credentials*: a ``(name, email)`` pair must not outlive its session.
    Each test also asserts the identity *is* present before the call.
    """

    @staticmethod
    def _minted_session_id(response) -> str:
        """Read the freshly minted id out of the response ``Set-Cookie``.

        Reading the client jar instead would be ambiguous once a test
        has seeded a prior cookie of its own — httpx raises
        ``CookieConflict`` when two cookies share a name across domains.
        """
        jar = SimpleCookie()
        jar.load(response.headers["set-cookie"])
        return jar[SESSION_COOKIE_NAME].value

    @staticmethod
    def _seed_identity(auth_app, session_id: str) -> None:
        store: InMemorySessionEdgarIdentityStore = auth_app.state.edgar_identity_store
        store.set(
            session_key(session_id), EdgarIdentity(name="Ada Lovelace", email="ada@example.com")
        )

    def test_login_clears_prior_session_edgar_identity(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        prior = secrets.token_urlsafe(32)
        self._seed_identity(auth_app, prior)
        auth_client.cookies.set(SESSION_COOKIE_NAME, prior)

        store = auth_app.state.edgar_identity_store
        # Non-vacuity guard: the identity must really be resident first.
        assert store.get(session_key(prior)) is not None

        response = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert response.status_code == 200
        assert store.get(session_key(prior)) is None

    def test_login_does_not_carry_identity_onto_the_new_session(
        self, auth_app, auth_client: TestClient
    ) -> None:
        """The delete must key off ``prior``, never the freshly minted id."""
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        prior = secrets.token_urlsafe(32)
        self._seed_identity(auth_app, prior)
        auth_client.cookies.set(SESSION_COOKIE_NAME, prior)

        response = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        assert response.status_code == 200
        minted = self._minted_session_id(response)
        assert minted != prior
        assert auth_app.state.edgar_identity_store.get(session_key(minted)) is None

    def test_signout_clears_session_edgar_identity(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        login = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        session_id = self._minted_session_id(login)
        self._seed_identity(auth_app, session_id)

        store = auth_app.state.edgar_identity_store
        assert store.get(session_key(session_id)) is not None

        response = auth_client.delete("/api/auth/session")
        assert response.status_code == 200
        assert store.get(session_key(session_id)) is None

    def test_signout_response_shape_is_unchanged(self, auth_app, auth_client: TestClient) -> None:
        """Rule **L**: the sign-out body stays ``{cleared: bool}``."""
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        login = auth_client.post(
            "/api/auth/login",
            json={"username": "alice", "auth_proof": _b64(b"p" * 32)},
        )
        self._seed_identity(auth_app, self._minted_session_id(login))

        body = auth_client.delete("/api/auth/session").json()
        assert set(body) == {"cleared"}


# ---------------------------------------------------------------------------
# Server-side sessions (D2, D130, D132; WI-2.2)
# ---------------------------------------------------------------------------


def _password_body(old: bytes, new: bytes) -> dict[str, object]:
    return {
        "auth_proof_old": _b64(old),
        "auth_proof_new": _b64(new),
        "salt_m": _b64(b"t" * SALT_BYTES),
        "locked_data_key": _b64(b"\x01" + b"n" * 60),
        "kdf_algo": "pbkdf2-sha256",
        "pbkdf2_iterations": 600_000,
    }


def _sign_in_again(auth_app, proof: bytes = b"p" * 32) -> TestClient:
    """Another browser of alice's."""
    client = TestClient(auth_app, base_url="https://testserver")
    body = {"username": "alice", "auth_proof": _b64(proof)}
    assert client.post("/api/auth/login", json=body).status_code == 200
    return client


def _signed_in(client: TestClient) -> bool:
    body = {"ciphertext_vault": _b64(vault_blob(b"ct")), "replaces": _b64(b"i" * 12)}
    status = client.post("/api/auth/vault", json=body).status_code
    assert status in {200, 401}
    return status == 200


@pytest.mark.security
@pytest.mark.decision("D2", "D130", "D132")
class TestServerSideSessions:
    def test_the_cookie_has_every_attribute_and_no_short_life(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        body = {"username": "alice", "auth_proof": _b64(b"p" * 32)}
        response = auth_client.post("/api/auth/login", json=body)
        (header,) = response.headers.get_list("set-cookie")
        value, *attributes = [part.strip() for part in header.split(";")]
        assert re.fullmatch(rf"{SESSION_COOKIE_NAME}=[A-Za-z0-9_-]{{43}}", value)
        assert {a.lower() for a in attributes} == {
            "httponly",
            "secure",
            "samesite=strict",
            "path=/",
            f"max-age={400 * 24 * 3600}",
        }
        assert value.partition("=")[2] not in response.text
        cleared = auth_client.delete("/api/auth/session").headers["set-cookie"].lower()
        for attribute in ("max-age=0", "httponly", "secure", "samesite=strict", "path=/"):
            assert attribute in cleared

    def test_a_restart_signs_nobody_out(self, auth_app, auth_client: TestClient) -> None:
        _login_as_alice(auth_app, auth_client)
        auth_app.state.session_store = SessionStore(auth_app.state.registry)
        assert _signed_in(auth_client)

    def test_a_made_up_cookie_is_nobody(self, auth_app, auth_client: TestClient) -> None:
        _enrol_user(auth_app)
        for forged in ("A" * 43, "x", "\x7f" * 43, "a" * 5000):
            assert _vault_update_as(auth_client, forged) == 401, forged[:8]

    def test_sign_out_ends_this_browser_only(self, auth_app, auth_client: TestClient) -> None:
        _login_as_alice(auth_app, auth_client)
        phone = _sign_in_again(auth_app)
        assert auth_client.delete("/api/auth/session").json() == {"cleared": True}
        assert _signed_in(phone) and not _signed_in(auth_client)

    def test_sign_out_everywhere_ends_every_browser_of_this_account_only(
        self, auth_app, auth_client: TestClient
    ) -> None:
        session_id = _login_as_alice(auth_app, auth_client)
        phone = _sign_in_again(auth_app)
        bob = TestClient(auth_app, base_url="https://testserver")
        _enrol_user(auth_app, username="bob", auth_proof=b"b" * 32)
        body = {"username": "bob", "auth_proof": _b64(b"b" * 32)}
        assert bob.post("/api/auth/login", json=body).status_code == 200
        identities = auth_app.state.edgar_identity_store
        for client in (auth_client, phone, bob):
            ada = {"name": "Ada", "email": "ada@example.com"}
            assert client.post("/api/session/edgar", json=ada).status_code == 201

        response = phone.delete("/api/auth/sessions")
        assert (response.status_code, response.json()) == (200, {"ended": 2})
        assert "max-age=0" in response.headers["set-cookie"].lower()
        assert not _signed_in(phone) and not _signed_in(auth_client) and _signed_in(bob)
        assert identities.get(session_key(session_id)) is None
        assert len(identities._entries) == 1
        assert phone.delete("/api/auth/sessions").status_code == 401

    def test_a_password_change_ends_every_other_session(
        self, auth_app, auth_client: TestClient
    ) -> None:
        old_id = _login_as_alice(auth_app, auth_client)
        thief = _sign_in_again(auth_app)
        body = _password_body(b"p" * 32, b"n" * 32)
        response = auth_client.post("/api/auth/password", json=body)
        assert response.status_code == 200
        assert response.json()["rotated"] is True
        assert not _signed_in(thief)
        # The browser that changed it stays signed in, under a new ID.
        assert _signed_in(auth_client)
        assert _minted_session_id(response) != old_id
        assert _vault_update_as(auth_client, old_id) == 401

    def test_a_refused_password_change_ends_nothing(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _login_as_alice(auth_app, auth_client)
        phone = _sign_in_again(auth_app)
        body = _password_body(b"wrong" * 6 + b"xx", b"n" * 32)
        assert auth_client.post("/api/auth/password", json=body).status_code == 401
        assert _signed_in(phone) and _signed_in(auth_client)

    def test_recovering_the_account_ends_every_session(
        self, auth_app, auth_client: TestClient
    ) -> None:
        _login_as_alice(auth_app, auth_client)
        link = auth_app.state.user_store.recover("alice")
        # Not before the link is used: issuing one is not proof of anything.
        assert _signed_in(auth_client)
        body = {
            "token": link.token,
            "salt_m": _b64(b"s" * SALT_BYTES),
            "auth_proof": _b64(b"n" * 32),
            "ciphertext_vault": _b64(vault_blob(b"empty")),
            "locked_data_key": _b64(LOCKED_KEY),
            "kdf_algo": "pbkdf2-sha256",
            "pbkdf2_iterations": 600_000,
        }
        assert auth_client.post("/api/auth/enrol", json=body).status_code == 201
        assert not _signed_in(auth_client)

    def test_no_session_id_reaches_a_log_line(
        self, auth_app, auth_client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Neither raw nor masked: not even its last four characters (G-1.8 c)."""
        package_logger = logging.getLogger(LOGGER_NAME)
        prior, package_logger.propagate = package_logger.propagate, True
        try:
            with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
                session_id = _login_as_alice(auth_app, auth_client)
                ada = {"name": "Ada", "email": "ada@example.com"}
                auth_client.post("/api/session/edgar", json=ada)
                auth_client.delete("/api/session/edgar")
                for _ in range(12):
                    key = {"provider": "openai", "api_key": ""}
                    auth_client.post("/api/providers/validate", json=key)
                auth_client.delete("/api/auth/session")
        finally:
            package_logger.propagate = prior
        logged = "\n".join(record.getMessage() for record in caplog.records)
        key = session_key(session_id)
        reference = session_reference(key)
        for line in ("session_create", "session_end", "edgar_identity_set"):
            assert any(line in x and reference in x for x in logged.splitlines()), line
        # The limit is the account's, so its line names the account and no session.
        assert "Rate limit exceeded: validate, user_id=1 on" in logged
        assert session_id[:6] not in logged and key[:8] not in logged
        assert mask_secret(session_id) not in logged


# ---------------------------------------------------------------------------
# The vault across page loads (D8, D11, D61, D130; WI-2.6)
# ---------------------------------------------------------------------------


def _cookie(response) -> tuple[str, int]:
    """The ID and the ``Max-Age`` of the one session cookie *response* sets."""
    (header,) = response.headers.get_list("set-cookie")
    jar = SimpleCookie()
    jar.load(header)
    return jar[SESSION_COOKIE_NAME].value, int(jar[SESSION_COOKIE_NAME]["max-age"])


@pytest.mark.security
@pytest.mark.decision("D8", "D11", "D130")
class TestVaultAcrossPageLoads:
    def _login(self, auth_app, client: TestClient) -> dict[str, object]:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        body = {"username": "alice", "auth_proof": _b64(b"p" * 32)}
        response = client.post("/api/auth/login", json=body)
        assert response.status_code == 200
        return response.json()

    def test_a_page_load_gets_the_piece_and_renews_the_same_cookie(
        self, auth_app, auth_client: TestClient
    ) -> None:
        signed_in = self._login(auth_app, auth_client)
        raw_id = auth_client.cookies[SESSION_COOKIE_NAME]
        for _ in range(2):
            loaded = auth_client.get("/api/auth/vault")
            assert loaded.status_code == 200
            assert loaded.headers["Cache-Control"] == "no-store"
            assert loaded.json()["vault_unlock"] == signed_in["vault_unlock"]
            assert _cookie(loaded) == (raw_id, 400 * 24 * 3600)
            attributes = loaded.headers["set-cookie"].lower()
            for attribute in ("httponly", "secure", "samesite=strict", "path=/"):
                assert attribute in attributes
            assert raw_id not in loaded.text
            # With it, a stolen session could guess at the password offline.
            assert "locked_data_key" not in loaded.json()
            assert signed_in["locked_data_key"] not in loaded.text

    def test_a_set_absolute_limit_is_not_extended(
        self, auth_app, auth_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("API_SESSION_ABSOLUTE_SECONDS", "7200")
        reload_settings()
        auth_app.state.session_store = SessionStore(auth_app.state.registry)
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        body = {"username": "alice", "auth_proof": _b64(b"p" * 32)}
        raw_id, age = _cookie(auth_client.post("/api/auth/login", json=body))
        assert 7190 <= age <= 7200
        with auth_app.state.registry.pool.connection() as conn:
            conn.execute(
                "UPDATE sessions SET created_at = created_at - interval '90 minutes', "
                "absolute_expires_at = absolute_expires_at - interval '90 minutes'"
            )
        same_id, age = _cookie(auth_client.get("/api/auth/vault"))
        assert same_id == raw_id
        assert 1790 <= age <= 1800
        with auth_app.state.registry.pool.connection() as conn:
            conn.execute("UPDATE sessions SET absolute_expires_at = now()")
        assert auth_client.get("/api/auth/vault").status_code == 401

    @pytest.mark.parametrize(
        "end",
        [
            "sign_out",
            "everywhere",
            "password_change",
            "recovery",
            "disable",
            "deletion",
            "idle_limit",
        ],
    )
    def test_whatever_ends_the_session_takes_the_piece_with_it(
        self, auth_app, auth_client: TestClient, end: str
    ) -> None:
        signed_in = self._login(auth_app, auth_client)
        user_id = signed_in["user_id"]
        old_id = auth_client.cookies[SESSION_COOKIE_NAME]
        phone = _sign_in_again(auth_app)
        store: UserStore = auth_app.state.user_store
        pool = auth_app.state.registry.pool
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT vault_unlock FROM sessions WHERE id_hash = %s",
                (bytes.fromhex(session_key(old_id)),),
            ).fetchone()
        piece = bytes(row[0])
        assert _b64(piece) == signed_in["vault_unlock"]

        if end == "sign_out":
            auth_client.delete("/api/auth/session")
        elif end == "everywhere":
            phone.delete("/api/auth/sessions")
        elif end == "password_change":
            body = _password_body(b"p" * 32, b"n" * 32)
            changed = phone.post("/api/auth/password", json=body)
            assert changed.status_code == 200
            # The browser that changed it goes on with a new piece.
            fresh = changed.json()["vault_unlock"]
            assert fresh != signed_in["vault_unlock"]
            assert phone.get("/api/auth/vault").json()["vault_unlock"] == fresh
        elif end == "recovery":
            use_link(store, store.recover("alice"), auth_proof=b"n" * 32)
        elif end == "disable":
            assert store.disable(user_id)
        elif end == "deletion":
            assert store.delete_user(user_id)
        else:
            with pool.connection() as conn:
                conn.execute("UPDATE sessions SET idle_expires_at = now()")
            assert auth_client.get("/api/auth/vault").status_code == 401
            auth_app.state.session_store.delete_expired()

        thief = TestClient(auth_app, base_url="https://testserver")
        thief.cookies.set(SESSION_COOKIE_NAME, old_id)
        refused = thief.get("/api/auth/vault")
        assert (refused.status_code, refused.json()["error"]) == (401, "session_required")
        with pool.connection() as conn:
            left = conn.execute(
                "SELECT count(*) FROM sessions WHERE vault_unlock = %s", (piece,)
            ).fetchone()
        assert left == (0,)

    def test_a_password_change_does_not_touch_the_vault(
        self, auth_app, auth_client: TestClient
    ) -> None:
        signed_in = self._login(auth_app, auth_client)
        body = _password_body(b"p" * 32, b"n" * 32)
        assert "ciphertext_vault" not in body
        assert auth_client.post("/api/auth/password", json=body).status_code == 200
        again = {"username": "alice", "auth_proof": _b64(b"n" * 32)}
        after = auth_client.post("/api/auth/login", json=again).json()
        assert after["ciphertext_vault"] == signed_in["ciphertext_vault"]
        assert after["locked_data_key"] == body["locked_data_key"]

    def test_no_key_piece_or_vault_reaches_a_log_line(
        self, auth_app, auth_client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        package_logger = logging.getLogger(LOGGER_NAME)
        prior, package_logger.propagate = package_logger.propagate, True
        try:
            with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
                seen = self._login(auth_app, auth_client)
                auth_client.get("/api/auth/vault")
                body = _password_body(b"p" * 32, b"n" * 32)
                fresh = auth_client.post("/api/auth/password", json=body).json()
        finally:
            package_logger.propagate = prior
        assert "password_change" in caplog.text
        for secret in (
            seen["vault_unlock"],
            seen["locked_data_key"],
            seen["ciphertext_vault"],
            fresh["vault_unlock"],
            body["locked_data_key"],
        ):
            assert secret not in caplog.text
            assert base64.urlsafe_b64decode(secret + "==").hex()[:16] not in caplog.text


@pytest.fixture(scope="module")
def recovery_keys() -> tuple[RecoveryPublicKey, RecoveryPublicKey]:
    """The organisation's key and somebody else's, as the server holds them."""
    keys = (rsa.generate_private_key(65537, 3072).public_key() for _ in range(2))
    ours, other = (
        RecoveryPublicKey(k.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo), 384)
        for k in keys
    )
    return ours, other


@pytest.mark.security
@pytest.mark.decision("D61", "D134")
class TestEscrowSeam:
    @staticmethod
    def _copy(key: RecoveryPublicKey) -> dict[str, str]:
        return {"escrow_data_key": _b64(b"\x01" + key.fingerprint + b"e" * 384)}

    @staticmethod
    def _stored(auth_app) -> bytes | None:
        with auth_app.state.registry.pool.connection() as conn:
            (value,) = conn.execute("SELECT escrow_data_key FROM users").fetchone()
        return value if value is None else bytes(value)

    def _login(self, auth_app, client: TestClient) -> dict[str, object]:
        _enrol_user(auth_app, auth_proof=b"p" * 32)
        body = {"username": "alice", "auth_proof": _b64(b"p" * 32)}
        return client.post("/api/auth/login", json=body).json()

    def test_nothing_is_asked_for_or_kept_while_the_mode_is_off(
        self, auth_app, auth_client: TestClient, recovery_keys
    ) -> None:
        """A configured key changes nothing by itself: the mode is the admin's choice."""
        auth_app.state.recovery_public_key = recovery_keys[0]
        assert self._login(auth_app, auth_client)["recovery_public_key"] is None
        refused = auth_client.post("/api/auth/escrow", json=self._copy(recovery_keys[0]))
        assert (refused.status_code, refused.json()["error"]) == (409, "recovery_off")
        assert self._stored(auth_app) is None

    def test_with_the_mode_on_a_sign_in_leaves_a_copy_for_the_current_key_only(
        self, auth_app, auth_client: TestClient, recovery_keys
    ) -> None:
        ours, other = recovery_keys
        auth_app.state.recovery_public_key = ours
        auth_app.state.chat_history_mode = ChatHistoryMode.ORGANISATION_RECOVERABLE
        assert self._login(auth_app, auth_client)["recovery_public_key"] == _b64(ours.spki)
        refused = auth_client.post("/api/auth/escrow", json=self._copy(other))
        assert (refused.status_code, refused.json()["error"]) == (400, "invalid_payload")
        assert self._stored(auth_app) is None
        assert auth_client.post("/api/auth/escrow", json=self._copy(ours)).json() == {
            "stored": True
        }
        assert self._stored(auth_app) == b"\x01" + ours.fingerprint + b"e" * 384
        # A new password keeps the data key, so the copy stays good.
        body = _password_body(b"p" * 32, b"n" * 32)
        assert auth_client.post("/api/auth/password", json=body).status_code == 200
        assert self._stored(auth_app) is not None
