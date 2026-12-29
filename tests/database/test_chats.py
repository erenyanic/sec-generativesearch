"""The store of encrypted chat turns on PostgreSQL (D10; WI-2.7)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql

from sec_generative_search.config.settings import ApiSettings
from sec_generative_search.core.exceptions import (
    AuthError,
    ConversationGoneError,
    DatabaseUnavailableError,
    FormerChatsGoneError,
    SessionEndedError,
)
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.user_auth import verify_enrolment_token
from sec_generative_search.database.chats import FORMER_CHATS_KEPT, ChatStore, FormerTurn
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.sessions import Session, SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, LOCKED_KEY, PostgresDatabase, enrol_account, vault_blob

pytestmark = [pytest.mark.security, pytest.mark.decision("D10")]

_PEPPER = "p"
_NOW = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    return MetadataRegistry(app_pool)


@pytest.fixture
def users(registry: MetadataRegistry) -> UserStore:
    return UserStore(registry, api_settings=ApiSettings(auth_pepper=_PEPPER), key_ring=KEY_RING)


@pytest.fixture
def store(registry: MetadataRegistry) -> ChatStore:
    return ChatStore(registry)


@pytest.fixture
def session_of(registry: MetadataRegistry, users: UserStore) -> Callable[[str], Session]:
    """Enrol somebody and sign them in."""
    sessions = SessionStore(registry, api_settings=ApiSettings())

    def sign_in(username: str) -> Session:
        session = sessions.resolve(sessions.create(enrol_account(users, username=username)))
        assert session is not None
        return session

    return sign_in


@pytest.fixture
def alice(session_of: Callable[[str], Session]) -> Session:
    return session_of("alice")


@pytest.fixture
def bob(session_of: Callable[[str], Session]) -> Session:
    return session_of("bob")


def _add(
    store: ChatStore,
    session: Session,
    conversation: UUID,
    text: str = "x",
    *,
    turn: UUID | None = None,
    starts: bool = True,
    now: datetime = _NOW,
) -> UUID:
    turn = turn or uuid4()
    store.add_turn(
        session,
        conversation,
        turn,
        question=vault_blob(b"q " + text.encode()),
        answer=vault_blob(b"a " + text.encode()),
        starts=starts,
        now=now,
    )
    return turn


def test_a_conversation_comes_back_in_its_order(store: ChatStore, alice: Session) -> None:
    conversation = uuid4()
    ids = [_add(store, alice, conversation, f"t{i}", starts=i == 0) for i in range(5)]
    turns, total = store.read_turns(alice.user_id, conversation, limit=3)
    assert ([t.turn_id for t in turns], total) == (ids[2:], 5)
    earlier, total = store.read_turns(alice.user_id, conversation, limit=3, offset=3)
    assert ([t.turn_id for t in earlier], total) == (ids[:2], 5)
    assert turns[0].question == vault_blob(b"q t2")
    assert turns[0].answer == vault_blob(b"a t2")
    assert turns[0].created_at == _NOW


def test_the_list_has_the_last_used_first_and_the_oldest_question(
    store: ChatStore, alice: Session
) -> None:
    first, second = uuid4(), uuid4()
    opener = _add(store, alice, first, "first")
    _add(store, alice, second, "second")
    _add(store, alice, first, "more", starts=False, now=_NOW + timedelta(hours=1))
    page, total = store.list_conversations(alice.user_id, limit=1)
    assert total == 2
    (row,) = page
    assert (row.conversation_id, row.first_turn_id, row.turns) == (first, opener, 2)
    assert row.question == vault_blob(b"q first")
    assert row.last_turn_at == _NOW + timedelta(hours=1)
    rest, _ = store.list_conversations(alice.user_id, limit=1, offset=1)
    assert [r.conversation_id for r in rest] == [second]


def test_the_same_turn_twice_is_one_turn(store: ChatStore, alice: Session) -> None:
    conversation = uuid4()
    turn = _add(store, alice, conversation, "as sent")
    _add(store, alice, conversation, "sent again", turn=turn)
    turns, total = store.read_turns(alice.user_id, conversation, limit=9)
    assert (total, turns[0].question) == (1, vault_blob(b"q as sent"))


def test_the_same_ids_belong_to_each_person_apart(
    store: ChatStore, alice: Session, bob: Session
) -> None:
    """IDs come from the browser, so somebody may send another's on purpose."""
    conversation, turn = uuid4(), uuid4()
    _add(store, alice, conversation, "hers", turn=turn)
    # He cannot add to hers, and starting one with its ID tells him nothing.
    with pytest.raises(ConversationGoneError):
        _add(store, bob, conversation, "his", starts=False)
    assert store.read_turns(bob.user_id, conversation, limit=9) == ([], 0)
    assert store.delete_conversation(bob.user_id, conversation) == 0
    _add(store, bob, conversation, "his", turn=turn)
    assert store.delete_all(bob.user_id) == 1
    turns, total = store.read_turns(alice.user_id, conversation, limit=9)
    assert (total, turns[0].question) == (1, vault_blob(b"q hers"))


def test_a_deleted_conversation_is_gone_and_does_not_come_back(
    registry: MetadataRegistry, store: ChatStore, alice: Session
) -> None:
    conversation, other = uuid4(), uuid4()
    _add(store, alice, conversation)
    _add(store, alice, conversation, starts=False)
    _add(store, alice, other)
    assert store.delete_conversation(alice.user_id, conversation) == 2
    assert store.read_turns(alice.user_id, conversation, limit=9) == ([], 0)
    # Another tab still shows it and goes on.
    with pytest.raises(ConversationGoneError):
        _add(store, alice, conversation, starts=False)
    rows, total = store.list_conversations(alice.user_id, limit=9)
    assert ([r.conversation_id for r in rows], total) == ([other], 1)
    assert store.delete_all(alice.user_id) == 1
    assert store.list_conversations(alice.user_id, limit=9) == ([], 0)
    with registry.pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM chat_turns").fetchone() == (0,)


def test_a_turn_cannot_slip_past_a_deletion_at_the_same_moment(
    registry: MetadataRegistry, store: ChatStore, alice: Session
) -> None:
    """The turn waits for the deletion, looks again and finds nothing to add to."""
    conversation = uuid4()
    _add(store, alice, conversation)
    waiting = threading.Event()

    def add() -> object:
        waiting.set()
        try:
            return _add(store, alice, conversation, starts=False)
        except ConversationGoneError as exc:
            return exc

    with ThreadPoolExecutor(1) as other_tab:
        with registry.pool.connection() as conn:
            conn.execute("SELECT 1 FROM users WHERE id = %s FOR NO KEY UPDATE", (alice.user_id,))
            conn.execute("DELETE FROM chat_turns WHERE user_id = %s", (alice.user_id,))
            result = other_tab.submit(add)
            assert waiting.wait(5)
            with pytest.raises(TimeoutError):
                result.result(timeout=0.3)
        assert isinstance(result.result(timeout=5), ConversationGoneError)
    assert store.list_conversations(alice.user_id, limit=9) == ([], 0)


def _recover(users: UserStore, username: str) -> None:
    users.complete_enrolment(
        verify_enrolment_token(users.recover(username).token, _PEPPER),
        salt_m=b"r" * 16,
        auth_proof=b"r" * 32,
        ciphertext_vault=vault_blob(b"new", b"r" * 12),
        locked_data_key=LOCKED_KEY,
        kdf_algo="pbkdf2-sha256",
        pbkdf2_iterations=600_000,
    )


def _former(registry: MetadataRegistry) -> list[tuple[int, int]]:
    """Whose old keys are kept, each with how many turns."""
    with registry.pool.connection() as conn:
        return conn.execute(
            "SELECT k.user_id, count(t.id) FROM former_data_keys k "
            "LEFT JOIN chat_turns t ON t.former_key_id = k.id GROUP BY k.id ORDER BY k.id"
        ).fetchall()


@pytest.mark.decision("D11")
def test_a_recovery_sets_the_chats_aside_with_what_opens_them(
    registry: MetadataRegistry,
    store: ChatStore,
    users: UserStore,
    alice: Session,
    bob: Session,
) -> None:
    conversation = uuid4()
    for session in (alice, bob):
        _add(store, session, conversation)
    columns = "salt_m, auth_hash, pepper_version, kdf_algo, pbkdf2_iterations, locked_data_key"
    with registry.pool.connection() as conn:
        old = conn.execute(
            f"SELECT {columns} FROM password_credentials WHERE user_id = %s",  # noqa: S608
            (alice.user_id,),
        ).fetchone()
    # The link alone changes nothing: it may never be used.
    users.recover("alice")
    assert store.list_conversations(alice.user_id, limit=9)[1] == 1
    _recover(users, "alice")
    # The new key opens none of them, so nothing shows them or goes on with them ...
    assert store.list_conversations(alice.user_id, limit=9) == ([], 0)
    assert store.read_turns(alice.user_id, conversation, limit=9) == ([], 0)
    assert store.list_conversations(bob.user_id, limit=9)[1] == 1
    # ... but they are there, with the old credential, which opens the old key.
    assert _former(registry) == [(alice.user_id, 1)]
    with registry.pool.connection() as conn:
        kept = conn.execute(f"SELECT {columns} FROM former_data_keys").fetchone()  # noqa: S608
    assert kept == old
    assert kept is not None
    assert users._open_copy(bytes(kept[5]), alice.user_id) == LOCKED_KEY
    # A request from before, still on its way with the old key, does not land.
    with pytest.raises(SessionEndedError):
        _add(store, alice, uuid4())


def test_chats_set_aside_are_deleted_after_thirty_days_each_with_its_key(
    registry: MetadataRegistry,
    store: ChatStore,
    users: UserStore,
    alice: Session,
    bob: Session,
) -> None:
    assert timedelta(days=30) == FORMER_CHATS_KEPT
    for session in (alice, bob):
        _add(store, session, uuid4())
    _recover(users, "alice")
    with registry.pool.connection() as conn:
        (due,) = conn.execute("SELECT delete_at FROM former_data_keys").fetchone() or (None,)
    assert abs(due - datetime.now(UTC) - FORMER_CHATS_KEPT) < timedelta(minutes=1)
    # A second recovery, without a chat in between, neither adds a key nor resets the date.
    _recover(users, "alice")
    assert _former(registry) == [(alice.user_id, 1)]
    assert store.delete_expired(now=due - timedelta(seconds=1)) == 0
    assert _former(registry) == [(alice.user_id, 1)]
    assert store.delete_expired(now=due) == 1
    with registry.pool.connection() as conn:
        assert conn.execute("SELECT user_id FROM chat_turns").fetchall() == [(bob.user_id,)]


def test_deleting_everything_deletes_what_was_set_aside(
    registry: MetadataRegistry, store: ChatStore, users: UserStore, alice: Session, bob: Session
) -> None:
    for session in (alice, bob):
        _add(store, session, uuid4())
        _recover(users, session.username)
    assert store.delete_all(alice.user_id) == 1
    assert _former(registry) == [(bob.user_id, 1)]
    assert users.delete_user(bob.user_id)
    assert _former(registry) == []


def test_deleting_the_account_deletes_its_chats(
    registry: MetadataRegistry, store: ChatStore, users: UserStore, alice: Session, bob: Session
) -> None:
    for session in (alice, bob):
        _add(store, session, uuid4())
    assert users.delete_user(alice.user_id)
    with registry.pool.connection() as conn:
        assert conn.execute("SELECT user_id FROM chat_turns").fetchall() == [(bob.user_id,)]


@pytest.fixture
def again(registry: MetadataRegistry, users: UserStore) -> Callable[[str], Session]:
    """Recover an account and sign it in with the new password."""
    sessions = SessionStore(registry, api_settings=ApiSettings())

    def recover(username: str) -> Session:
        _recover(users, username)
        record = users.get_by_username(username)
        assert record is not None
        session = sessions.resolve(sessions.create(record.id))
        assert session is not None
        return session

    return recover


def _renewed(turn: FormerTurn) -> FormerTurn:
    """The turn as the browser sends it back: another blob in the same place."""
    text = turn.question[13:-16]
    return FormerTurn(
        turn.conversation_id,
        turn.turn_id,
        vault_blob(text, b"n" * 12),
        vault_blob(b"a " + text[2:], b"n" * 12),
    )


@pytest.mark.decision("D65", "D11")
def test_chats_come_back_in_their_place_and_the_old_key_goes_with_the_last(
    registry: MetadataRegistry,
    store: ChatStore,
    alice: Session,
    bob: Session,
    again: Callable[[str], Session],
) -> None:
    old, other = uuid4(), uuid4()
    first = _add(store, alice, old, "one")
    _add(store, alice, old, "two", starts=False, now=_NOW + timedelta(hours=1))
    _add(store, alice, other, "three", now=_NOW + timedelta(hours=2))
    _add(store, bob, uuid4(), "his")
    session = again("alice")
    new = uuid4()
    _add(store, session, new, "since then", now=_NOW + timedelta(days=1))

    (former,) = store.list_former(alice.user_id)
    assert (former.turns, former.kdf_algo, former.salt_m) == (3, "pbkdf2-sha256", b"s" * 16)
    page, total = store.read_former_turns(alice.user_id, former.key_id, limit=2)
    assert (total, [t.question for t in page]) == (3, [vault_blob(b"q one"), vault_blob(b"q two")])

    assert store.restore_turns(session, former.key_id, map(_renewed, page)) == 1
    # Repeated, because the answer was lost: nothing changes.
    assert store.restore_turns(session, former.key_id, map(_renewed, page)) == 1
    # What is left moves up, so a browser always asks for the first page.
    rest, total = store.read_former_turns(alice.user_id, former.key_id, limit=2)
    assert (total, [t.question for t in rest]) == (1, [vault_blob(b"q three")])
    assert store.restore_turns(session, former.key_id, map(_renewed, rest)) == 0

    assert store.list_former(alice.user_id) == [] and _former(registry) == []
    rows, _ = store.list_conversations(alice.user_id, limit=9)
    # In the old order, below what came after it, each with its own date.
    assert [r.conversation_id for r in rows] == [new, other, old]
    turns, _ = store.read_turns(alice.user_id, old, limit=9)
    assert [t.created_at for t in turns] == [_NOW, _NOW + timedelta(hours=1)]
    assert turns[0].turn_id == first
    assert turns[0].question == vault_blob(b"q one", b"n" * 12)
    # And they are ordinary chats again.
    _add(store, session, old, "goes on", starts=False)
    with pytest.raises(FormerChatsGoneError):
        store.restore_turns(session, former.key_id, [])


@pytest.mark.decision("D65", "D28")
def test_nobody_reaches_or_overwrites_anothers_chats_set_aside(
    registry: MetadataRegistry,
    store: ChatStore,
    users: UserStore,
    alice: Session,
    bob: Session,
    again: Callable[[str], Session],
) -> None:
    conversation, turn = uuid4(), uuid4()
    _add(store, alice, conversation, "hers", turn=turn)
    _add(store, bob, conversation, "his", turn=turn)
    again("alice")
    (hers,) = store.list_former(alice.user_id)
    forged = FormerTurn(conversation, turn, vault_blob(b"forged"), vault_blob(b"forged"))
    assert store.list_former(bob.user_id) == []
    assert store.read_former_turns(bob.user_id, hers.key_id, limit=9) == ([], 0)
    assert store.delete_former(bob.user_id, hers.key_id) == 0
    with pytest.raises(FormerChatsGoneError):
        store.restore_turns(bob, hers.key_id, [forged])
    with pytest.raises(FormerChatsGoneError):
        users.open_former_key(bob.user_id, hers.key_id, b"a" * 32)
    # Nor does it replace a present turn of one's own.
    his = again("bob")
    (own,) = store.list_former(bob.user_id)
    present = _add(store, his, uuid4(), "present")
    ((conv, *_),) = [
        (r.conversation_id,) for r in store.list_conversations(bob.user_id, limit=9)[0]
    ]
    swap = FormerTurn(conv, present, vault_blob(b"forged"), vault_blob(b"forged"))
    assert store.restore_turns(his, own.key_id, [swap]) == 1
    assert store.read_turns(bob.user_id, conv, limit=9)[0][0].question == vault_blob(b"q present")
    assert _former(registry) == [(alice.user_id, 1), (bob.user_id, 1)]
    assert store.delete_former(bob.user_id, own.key_id) == 1
    assert _former(registry) == [(alice.user_id, 1)]
    assert store.list_conversations(bob.user_id, limit=9)[1] == 1


@pytest.mark.decision("D65", "D11")
def test_a_recovery_in_the_middle_stops_what_the_new_key_could_not_open(
    registry: MetadataRegistry,
    store: ChatStore,
    alice: Session,
    again: Callable[[str], Session],
) -> None:
    for i in range(2):
        _add(store, alice, uuid4(), f"t{i}")
    session = again("alice")
    (former,) = store.list_former(alice.user_id)
    page, _ = store.read_former_turns(alice.user_id, former.key_id, limit=1)
    store.restore_turns(session, former.key_id, map(_renewed, page))
    later = again("alice")
    with pytest.raises(SessionEndedError):
        store.restore_turns(session, former.key_id, map(_renewed, page))
    # Two forgotten passwords, each with its turn and its own date.
    assert [f.turns for f in store.list_former(alice.user_id)] == [1, 1]
    assert store.list_conversations(later.user_id, limit=9) == ([], 0)


@pytest.mark.decision("D65", "D4")
def test_the_old_key_is_for_the_old_password_alone_and_wrong_ones_lock(
    registry: MetadataRegistry,
    store: ChatStore,
    users: UserStore,
    alice: Session,
    again: Callable[[str], Session],
) -> None:
    _add(store, alice, uuid4())
    again("alice")
    (former,) = store.list_former(alice.user_id)
    assert users.open_former_key(alice.user_id, former.key_id, b"a" * 32) == LOCKED_KEY
    # The present password is not the old one.
    for i in range(10):
        with pytest.raises(AuthError, match="old password"):
            users.open_former_key(alice.user_id, former.key_id, b"r" * 32)
        if i == 4:
            # The right old password forgives nothing: it would reset the lock's count
            # for somebody who guesses at the present one.
            users.open_former_key(alice.user_id, former.key_id, b"a" * 32)
    # Ten failures lock the account, here and for a sign-in, like ten failed sign-ins.
    with pytest.raises(AuthError, match="locked"):
        users.open_former_key(alice.user_id, former.key_id, b"a" * 32)
    with pytest.raises(AuthError, match="locked"):
        users.verify_login("alice", b"r" * 32)
    users.unlock(alice.user_id)
    assert users.open_former_key(alice.user_id, former.key_id, b"a" * 32) == LOCKED_KEY


def test_the_database_refuses_what_is_not_an_encrypted_turn(
    registry: MetadataRegistry, alice: Session
) -> None:
    good = vault_blob(b"x")
    for question, answer in (
        (b"plain text that is long enough to pass", good),
        (good, b"\x02" + good[1:]),
        (b"\x01" + b"x" * 28, good),
        (b"\x01" + b"x" * 4096, good),
        (good, b"\x01" + b"x" * 524_288),
    ):
        with registry.pool.connection() as conn, pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO chat_turns "
                "(user_id, conversation_id, turn_id, created_at, question, answer) "
                "VALUES (%s, %s, %s, now(), %s, %s)",
                (alice.user_id, uuid4(), uuid4(), question, answer),
            )


def test_the_app_cannot_change_a_stored_turn(registry: MetadataRegistry) -> None:
    for column in ("question", "answer", "user_id", "created_at"):
        with (
            registry.pool.connection() as conn,
            pytest.raises(psycopg.errors.InsufficientPrivilege),
        ):
            name = sql.Identifier(column)
            conn.execute(sql.SQL("UPDATE chat_turns SET {} = {}").format(name, name))


@pytest.mark.decision("D81")
def test_a_log_line_names_no_conversation_and_chatting_leaves_none(
    store: ChatStore, alice: Session, caplog: pytest.LogCaptureFixture
) -> None:
    package = logging.getLogger(LOGGER_NAME)
    propagate, package.propagate = package.propagate, True
    try:
        conversation = uuid4()
        with caplog.at_level(logging.DEBUG):
            turn = _add(store, alice, conversation)
            store.list_conversations(alice.user_id, limit=9)
            store.read_turns(alice.user_id, conversation, limit=9)
            assert "chat" not in caplog.text
            store.delete_conversation(alice.user_id, conversation)
            _add(store, alice, conversation)
            store.delete_all(alice.user_id)
    finally:
        package.propagate = propagate
    assert "chat_delete" in caplog.text and "chat_delete_all" in caplog.text
    for secret in (str(conversation), str(turn), "alice", alice.key):
        assert secret not in caplog.text
    listed = store.list_conversations(alice.user_id, limit=9)
    assert "q x" not in repr(store) + repr(listed)


@pytest.mark.decision("D74")
def test_an_outage_is_never_no_such_conversation(alice: Session) -> None:
    class Down:
        def connection(self) -> None:
            raise psycopg.OperationalError("the server closed the connection")

    class Registry:
        pool = Down()

    store = ChatStore(Registry())  # type: ignore[arg-type]
    for call in (
        lambda: _add(store, alice, uuid4()),
        lambda: store.list_conversations(alice.user_id, limit=1),
        lambda: store.read_turns(alice.user_id, uuid4(), limit=1),
        lambda: store.delete_conversation(alice.user_id, uuid4()),
        lambda: store.delete_all(alice.user_id),
        lambda: store.list_former(alice.user_id),
        lambda: store.read_former_turns(alice.user_id, 1, limit=1),
        lambda: store.restore_turns(alice, 1, []),
        lambda: store.delete_former(alice.user_id, 1),
    ):
        with pytest.raises(DatabaseUnavailableError):
            call()
