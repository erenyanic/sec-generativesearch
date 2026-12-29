"""The routes of a person's own chat history, on the real stores (D10, D134; WI-2.7)."""

from __future__ import annotations

import asyncio
import base64
import importlib
import logging
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.exceptions import DatabaseUnavailableError
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.security import ChatHistoryMode
from sec_generative_search.core.vault_formats import MAX_CHAT_ANSWER_BYTES, MAX_CHAT_QUESTION_BYTES
from sec_generative_search.database import MetadataRegistry
from sec_generative_search.database.chats import ChatStore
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

pytestmark = [pytest.mark.security, pytest.mark.decision("D10")]


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


@pytest.fixture
def app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_pool: PostgresPool,
    empty_tables: PostgresDatabase,
) -> Iterator[FastAPI]:
    from sec_generative_search.api.app import create_app

    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith(("API_", "DB_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("API_AUTH_PEPPER", "pepper-not-a-secret")
    reload_settings()
    app = create_app()
    registry = MetadataRegistry(app_pool)
    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.user_store = UserStore(registry, key_ring=KEY_RING)
    app.state.chat_store = ChatStore(registry)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    yield app
    reload_settings()


def _signed_in(app: FastAPI, username: str) -> TestClient:
    user_id = enrol_account(app.state.user_store, username=username)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, app.state.session_store.create(user_id))
    return client


@pytest.fixture
def alice(app: FastAPI) -> TestClient:
    return _signed_in(app, "alice")


@pytest.fixture
def bob(app: FastAPI) -> TestClient:
    return _signed_in(app, "bob")


def _turn(text: str = "x", *, starts: bool = True) -> dict[str, object]:
    return {
        "turn_id": str(uuid4()),
        "question": _b64(vault_blob(b"q " + text.encode())),
        "answer": _b64(vault_blob(b"a " + text.encode())),
        "starts": starts,
    }


def test_a_turn_is_stored_listed_read_and_deleted(alice: TestClient) -> None:
    conversation, turn = str(uuid4()), _turn("one")
    stored = alice.post(f"/api/chats/{conversation}/turns", json=turn)
    assert (stored.status_code, stored.json()) == (201, {"stored": True})
    listed = alice.get("/api/chats")
    assert listed.headers["cache-control"] == "no-store"
    (row,) = listed.json()["conversations"]
    assert (listed.json()["storing"], listed.json()["total"]) == (True, 1)
    assert row == {
        "conversation_id": conversation,
        "first_turn_id": turn["turn_id"],
        "question": turn["question"],
        "turns": 1,
        "last_turn_at": row["last_turn_at"],
    }
    read = alice.get(f"/api/chats/{conversation}").json()
    (back,) = read["turns"]
    assert {k: back[k] for k in ("turn_id", "question", "answer")} == {
        k: turn[k] for k in ("turn_id", "question", "answer")
    }
    assert read["total"] == 1
    assert alice.delete(f"/api/chats/{conversation}").json() == {"deleted_turns": 1}
    gone = alice.get(f"/api/chats/{conversation}")
    assert (gone.status_code, gone.json()["error"]) == (404, "conversation_not_found")
    more = alice.post(f"/api/chats/{conversation}/turns", json=_turn(starts=False))
    assert (more.status_code, more.json()["error"]) == (404, "conversation_not_found")
    assert alice.get("/api/chats").json()["total"] == 0


@pytest.mark.decision("D3", "D28")
def test_one_account_cannot_read_change_or_delete_anothers(
    alice: TestClient, bob: TestClient
) -> None:
    conversation = str(uuid4())
    alice.post(f"/api/chats/{conversation}/turns", json=_turn("hers"))
    before = alice.get(f"/api/chats/{conversation}").json()

    assert bob.get("/api/chats?user_id=1").json()["conversations"] == []
    foreign = bob.get(f"/api/chats/{conversation}")
    never = bob.get(f"/api/chats/{uuid4()}")
    assert foreign.status_code == never.status_code == 404
    assert foreign.json() == never.json()
    added = bob.post(f"/api/chats/{conversation}/turns", json=_turn("his", starts=False))
    assert added.status_code == 404
    assert bob.delete(f"/api/chats/{conversation}").json() == {"deleted_turns": 0}
    assert bob.delete("/api/chats?confirm=true").json() == {"deleted_turns": 0}
    # The body cannot name an owner.
    named = {**_turn("his"), "user_id": 1}
    assert bob.post(f"/api/chats/{conversation}/turns", json=named).status_code == 422
    assert alice.get(f"/api/chats/{conversation}").json() == before


def test_deleting_everything_has_to_be_meant(alice: TestClient) -> None:
    for _ in range(2):
        alice.post(f"/api/chats/{uuid4()}/turns", json=_turn())
    for path in ("/api/chats", "/api/chats/", "/api/chats?confirm=false"):
        refused = alice.delete(path)
        assert (refused.status_code, refused.json()["error"]) == (400, "confirmation_required")
    assert alice.get("/api/chats").json()["total"] == 2
    assert alice.delete("/api/chats?confirm=true").json() == {"deleted_turns": 2}
    assert alice.get("/api/chats").json()["total"] == 0


@pytest.mark.decision("D134")
def test_with_the_mode_off_nothing_new_is_stored_and_the_rest_can_be_deleted(
    app: FastAPI, alice: TestClient
) -> None:
    conversation = str(uuid4())
    alice.post(f"/api/chats/{conversation}/turns", json=_turn())
    app.state.chat_history_mode = ChatHistoryMode.OFF
    refused = alice.post(f"/api/chats/{conversation}/turns", json=_turn(starts=False))
    assert (refused.status_code, refused.json()["error"]) == (409, "chat_history_off")
    listed = alice.get("/api/chats").json()
    assert (listed["storing"], listed["total"]) == (False, 1)
    assert alice.get(f"/api/chats/{conversation}").json()["total"] == 1
    assert alice.delete(f"/api/chats/{conversation}").json() == {"deleted_turns": 1}


def test_only_an_encrypted_turn_in_a_known_format_is_taken(alice: TestClient) -> None:
    path = f"/api/chats/{uuid4()}/turns"
    good = _turn()
    for field, largest in (
        ("question", MAX_CHAT_QUESTION_BYTES),
        ("answer", MAX_CHAT_ANSWER_BYTES),
    ):
        for blob in (b"\x02" + b"x" * 40, b"What are Apple's risks this year, please?"):
            refused = alice.post(path, json={**good, field: _b64(blob)})
            assert (refused.status_code, refused.json()["error"]) == (400, "invalid_payload")
        over = {**good, field: _b64(b"\x01" + b"x" * largest)}
        assert alice.post(path, json=over).status_code in {400, 422}
    assert alice.get("/api/chats").json()["total"] == 0
    # The largest of both does pass every limit on the way.
    full = {
        **good,
        "question": _b64(b"\x01" + b"x" * (MAX_CHAT_QUESTION_BYTES - 1)),
        "answer": _b64(b"\x01" + b"x" * (MAX_CHAT_ANSWER_BYTES - 1)),
    }
    assert alice.post(path, json=full).status_code == 201


def test_a_long_history_comes_in_pages(app: FastAPI, alice: TestClient) -> None:
    conversation = str(uuid4())
    ids = []
    for i in range(23):
        turn = _turn(str(i), starts=i == 0)
        ids.append(turn["turn_id"])
        assert alice.post(f"/api/chats/{conversation}/turns", json=turn).status_code == 201
    newest = alice.get(f"/api/chats/{conversation}").json()
    assert ([t["turn_id"] for t in newest["turns"]], newest["total"]) == (ids[3:], 23)
    earlier = alice.get(f"/api/chats/{conversation}?offset=20").json()
    assert [t["turn_id"] for t in earlier["turns"]] == ids[:3]
    # Past the end is an empty page, not a conversation that is gone.
    assert alice.get(f"/api/chats/{conversation}?offset=40").json() == {"turns": [], "total": 23}
    assert alice.get(f"/api/chats/{conversation}?offset=-1").status_code == 422


@pytest.mark.decision("D2")
def test_another_site_cannot_write_or_delete(alice: TestClient) -> None:
    foreign = {"Sec-Fetch-Site": "cross-site"}
    path = f"/api/chats/{uuid4()}"
    for answer in (
        alice.post(f"{path}/turns", json=_turn(), headers=foreign),
        alice.delete(path, headers=foreign),
        alice.delete("/api/chats?confirm=true", headers=foreign),
    ):
        assert (answer.status_code, answer.json()["error"]) == (403, "cross_site_request")


def _forget_password(app: FastAPI, username: str) -> TestClient:
    """Recover the account (new proof ``n…``) and sign in on a new browser."""
    store: UserStore = app.state.user_store
    user_id = use_link(store, store.recover(username), auth_proof=b"n" * 32)
    client = TestClient(app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, app.state.session_store.create(user_id))
    return client


@pytest.mark.decision("D65")
def test_a_session_alone_gets_nothing_to_guess_the_old_password_with(
    app: FastAPI, alice: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    alice.post(f"/api/chats/{uuid4()}/turns", json=_turn("old"))
    with app.state.registry.pool.connection() as conn:
        old_hash, sealed = conn.execute(
            "SELECT auth_hash, locked_data_key FROM password_credentials"
        ).fetchone()
    session = _forget_password(app, "alice")
    listed = session.get("/api/chats/former")
    assert listed.headers["cache-control"] == "no-store"
    (former,) = listed.json()["former"]
    assert set(former) == {
        "id", "turns", "delete_at", "salt_m", "kdf_algo", "pbkdf2_iterations"
    }  # fmt: skip
    base = f"/api/chats/former/{former['id']}"
    turns = session.get(f"{base}/turns")
    assert (turns.json()["total"], set(turns.json()["turns"][0])) == (
        1,
        {"conversation_id", "turn_id", "question", "answer"},
    )
    refused = session.post(f"{base}/unlock", json={"auth_proof": _b64(b"w" * 32)})
    assert (refused.status_code, refused.json()["error"]) == (401, "old_password_refused")
    no_proof = session.post(f"{base}/unlock", json={})
    assert no_proof.status_code == 422
    for answer in (listed, turns, refused, no_proof, session.get("/api/auth/vault")):
        for secret in (LOCKED_KEY, bytes(old_hash), bytes(sealed)):
            assert _b64(secret) not in answer.text
        assert "locked_data_key" not in answer.text

    package = logging.getLogger(LOGGER_NAME)
    propagate, package.propagate = package.propagate, True
    try:
        with caplog.at_level(logging.DEBUG):
            opened = session.post(f"{base}/unlock", json={"auth_proof": _b64(b"a" * 32)})
    finally:
        package.propagate = propagate
    assert (opened.status_code, opened.json()) == (200, {"locked_data_key": _b64(LOCKED_KEY)})
    assert opened.headers["cache-control"] == "no-store"
    assert "former_key_opened" in caplog.text
    for secret in (_b64(LOCKED_KEY), _b64(b"a" * 32), "alice"):
        assert secret not in caplog.text


@pytest.mark.decision("D65", "D4")
def test_guessing_the_old_password_uses_up_the_sign_in_limit(
    app: FastAPI, alice: TestClient
) -> None:
    alice.post(f"/api/chats/{uuid4()}/turns", json=_turn())
    session = _forget_password(app, "alice")
    (former,) = session.get("/api/chats/former").json()["former"]
    unlock = f"/api/chats/former/{former['id']}/unlock"
    right, wrong = {"auth_proof": _b64(b"a" * 32)}, {"auth_proof": _b64(b"w" * 32)}
    # A right one is given back, however often.
    for _ in range(5):
        assert session.post(unlock, json=right).status_code == 200
    assert [session.post(unlock, json=wrong).status_code for _ in range(3)] == [401] * 3
    for body in (wrong, right):
        limited = session.post(unlock, json=body)
        assert (limited.status_code, limited.json()["error"]) == (429, "rate_limited")
    # One limit for both doors.
    login = {"username": "alice", "auth_proof": _b64(b"n" * 32)}
    assert session.post("/api/auth/login", json=login).status_code == 429


@pytest.mark.decision("D65")
def test_old_chats_come_back_or_go_on_request(
    app: FastAPI, alice: TestClient, bob: TestClient
) -> None:
    conversation = str(uuid4())
    alice.post(f"/api/chats/{conversation}/turns", json=_turn("one"))
    session = _forget_password(app, "alice")
    app.state.chat_history_mode = ChatHistoryMode.OFF  # Nothing new, but these are not new.
    (former,) = session.get("/api/chats/former").json()["former"]
    base = f"/api/chats/former/{former['id']}"
    (turn,) = session.get(f"{base}/turns").json()["turns"]
    renewed = {**turn, "question": _b64(vault_blob(b"again")), "answer": _b64(vault_blob(b"yes"))}
    # Somebody else's is answered like one that never was.
    for path in (base, "/api/chats/former/99999"):
        assert bob.get(f"{path}/turns").json() == {"turns": [], "total": 0}
        assert bob.delete(path).json() == {"deleted_turns": 0}
        for answer in (
            bob.post(f"{path}/turns", json={"turns": [renewed]}),
            bob.post(f"{path}/unlock", json={"auth_proof": _b64(b"a" * 32)}),
        ):
            assert (answer.status_code, answer.json()["error"]) == (404, "former_chats_gone")
    for bad in ([], [{**renewed, "answer": _b64(b"\x02" + b"x" * 40)}], [renewed] * 21):
        assert session.post(f"{base}/turns", json={"turns": bad}).status_code in {400, 422}
    assert session.post(f"{base}/turns", json={"turns": [renewed]}).json() == {"left": 0}
    (back,) = session.get(f"/api/chats/{conversation}").json()["turns"]
    assert back["question"] == renewed["question"]
    assert session.get("/api/chats/former").json() == {"former": []}

    second = _forget_password(app, "alice")
    (former,) = second.get("/api/chats/former").json()["former"]
    path = f"/api/chats/former/{former['id']}"
    foreign = second.delete(path, headers={"Sec-Fetch-Site": "cross-site"})
    assert (foreign.status_code, foreign.json()["error"]) == (403, "cross_site_request")
    assert second.delete(path).json() == {"deleted_turns": 1}
    with app.state.registry.pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM chat_turns").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM former_data_keys").fetchone() == (0,)


def test_the_largest_turn_comes_back_and_too_large_a_batch_does_not(
    app: FastAPI, alice: TestClient
) -> None:
    for _ in range(2):
        alice.post(f"/api/chats/{uuid4()}/turns", json=_turn())
    session = _forget_password(app, "alice")
    (former,) = session.get("/api/chats/former").json()["former"]
    path = f"/api/chats/former/{former['id']}/turns"
    turns = [
        {
            **turn,
            "question": _b64(b"\x01" + b"x" * (MAX_CHAT_QUESTION_BYTES - 1)),
            "answer": _b64(b"\x01" + b"x" * (MAX_CHAT_ANSWER_BYTES - 1)),
        }
        for turn in session.get(path).json()["turns"]
    ]
    assert session.post(path, json={"turns": turns}).status_code == 413
    assert session.post(path, json={"turns": turns[:1]}).json() == {"left": 1}
    assert session.post(path, json={"turns": turns[1:]}).json() == {"left": 0}


def test_the_api_deletes_what_is_past_its_time_and_goes_on_after_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop that ends rate windows, sessions and the chats of forgotten passwords."""
    app_module = importlib.import_module("sec_generative_search.api.app")
    monkeypatch.setattr(app_module, "_CLEAN_UP_SECONDS", 0.001)
    done = threading.Event()
    calls: list[str] = []

    class Store:
        def clean_up(self) -> None:
            calls.append("counters")
            if len(calls) == 1:
                raise DatabaseUnavailableError("down")

        def __init__(self, name: str) -> None:
            self.name = name

        def delete_expired(self) -> None:
            calls.append(self.name)
            if self.name == "chats":
                done.set()

    async def run() -> None:
        stores = Store("counters"), Store("sessions"), Store("chats")
        loop = asyncio.create_task(app_module._clean_up(*stores))
        assert await asyncio.to_thread(done.wait, 5)
        loop.cancel()

    asyncio.run(run())
    assert calls[:4] == ["counters", "counters", "sessions", "chats"]
