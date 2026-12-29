"""Each person's chat history, encrypted by their browser (D10, D134; WI-2.7).

One row per turn: a question and its answer, both encrypted with the person's data
key, which the server never has.  In clear are whose turn it is, its random IDs and
its date, which lets old history be deleted by age without being read (D63).  A row is
written once and never changed.  A conversation is the turns that share its ID; it is
gone when they are.

**What is deleted stays deleted.**  Another tab or browser may still show a
conversation and add to it.  So only a turn that says it starts a conversation may do
so; any other needs one that is still there.  Writes and deletes of one account wait
for each other on its ``users`` row, or a turn could slip past a deletion that runs
at the same moment.

**A forgotten password sets the chats aside.**  The recovered account has a new data key,
which opens none of them.  They and the old locked copy of the old key stay for
:data:`FORMER_CHATS_KEPT`, in case the old password is remembered, and are then deleted
together.  Until then they are apart from the present chats: only the ``former``
methods list them, and :meth:`ChatStore.restore_turns` brings them back, once the
person's browser has opened them with the old password (WI-2.8).

Every method takes the account from the caller's session and touches its rows alone
(rule ID).  An outage raises :class:`DatabaseUnavailableError`: never "no such
conversation" (D74).  A log line says how much was deleted, never which conversation,
and nothing is logged when somebody chats (rule C).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from sec_generative_search.core.exceptions import (
    ConversationGoneError,
    FormerChatsGoneError,
    SessionEndedError,
)
from sec_generative_search.core.logging import audit_log
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error
from sec_generative_search.database.sessions import Session

__all__ = [
    "FORMER_CHATS_KEPT",
    "ChatStore",
    "Conversation",
    "FormerChats",
    "FormerTurn",
    "Turn",
    "set_chats_aside",
]

#: How long the chats of a forgotten password wait for it (owner, 2026-12-28).
FORMER_CHATS_KEPT = timedelta(days=30)


@dataclass(frozen=True)
class Turn:
    """A stored turn.  Its two blobs open only in the person's browser."""

    turn_id: UUID
    created_at: datetime
    question: bytes = field(repr=False)
    answer: bytes = field(repr=False)


@dataclass(frozen=True)
class Conversation:
    """A line in the list of conversations."""

    conversation_id: UUID
    #: The oldest turn that is left.  Its question serves as the title.
    first_turn_id: UUID
    question: bytes = field(repr=False)
    turns: int
    last_turn_at: datetime


@dataclass(frozen=True)
class FormerChats:
    """Chats that wait for a forgotten password, and how a browser proves that one.

    Neither the old hash nor the old locked key: those would let whoever holds a
    session guess at the password (``UserStore.open_former_key``).
    """

    key_id: int
    turns: int
    delete_at: datetime
    salt_m: bytes = field(repr=False)
    kdf_algo: str
    pbkdf2_iterations: int


@dataclass(frozen=True)
class FormerTurn:
    """A turn with its place: read under the old data key, or sent back under the new one."""

    conversation_id: UUID
    turn_id: UUID
    question: bytes = field(repr=False)
    answer: bytes = field(repr=False)


def _require_open(conn: psycopg.Connection[Any], session: Session) -> None:
    """Raise :class:`SessionEndedError` if the session has ended.

    A recovery ends it and gives the account a new data key, with which nobody could
    open what this session's browser encrypted.  Call it after :func:`_lock_account`,
    as a statement of its own: it has to see what the lock waited for.
    """
    if (
        conn.execute(
            "SELECT 1 FROM sessions WHERE id_hash = %s AND user_id = %s",
            (bytes.fromhex(session.key), session.user_id),
        ).fetchone()
        is None
    ):
        raise SessionEndedError("The session has ended.")


def _lock_account(conn: psycopg.Connection[Any], user_id: int) -> None:
    """Let one write to an account's chats finish before the next one looks."""
    conn.execute("SELECT 1 FROM users WHERE id = %s FOR NO KEY UPDATE", (user_id,))


def set_chats_aside(conn: psycopg.Connection[Any], user_id: int, now: datetime) -> None:
    """Keep an account's chats with the password credential that opens them.

    For a recovery, in its transaction and before it replaces the credential.  An
    account without chats leaves nothing behind.
    """
    row = conn.execute(
        "INSERT INTO former_data_keys (user_id, salt_m, auth_hash, pepper_version, kdf_algo, "
        "pbkdf2_iterations, locked_data_key, delete_at) "
        "SELECT user_id, salt_m, auth_hash, pepper_version, kdf_algo, pbkdf2_iterations, "
        "locked_data_key, %s FROM password_credentials p WHERE user_id = %s AND EXISTS "
        "(SELECT 1 FROM chat_turns t WHERE t.user_id = p.user_id AND t.former_key_id IS NULL) "
        "RETURNING id",
        (now + FORMER_CHATS_KEPT, user_id),
    ).fetchone()
    if row is not None:
        conn.execute(
            "UPDATE chat_turns SET former_key_id = %s WHERE user_id = %s AND former_key_id IS NULL",
            (row[0], user_id),
        )


class ChatStore:
    """Stores, lists, reads and deletes encrypted chat turns."""

    def __init__(self, registry: MetadataRegistry) -> None:
        self._pool = registry.pool

    def add_turn(
        self,
        session: Session,
        conversation_id: UUID,
        turn_id: UUID,
        *,
        question: bytes,
        answer: bytes,
        starts: bool,
        now: datetime | None = None,
    ) -> None:
        """Store a turn at the end of a conversation.

        Sending the same turn again changes nothing, so a browser that got no answer
        may simply repeat it.

        Raises :class:`ConversationGoneError` unless the conversation exists or this
        turn *starts* it, and :class:`SessionEndedError` if the session has ended.
        """
        user_id = session.user_id
        try:
            with self._pool.connection() as conn:
                _lock_account(conn, user_id)
                _require_open(conn, session)
                if (
                    not starts
                    and conn.execute(
                        "SELECT 1 FROM chat_turns WHERE user_id = %s AND conversation_id = %s "
                        "AND former_key_id IS NULL LIMIT 1",
                        (user_id, conversation_id),
                    ).fetchone()
                    is None
                ):
                    raise ConversationGoneError("There is no such conversation.")
                conn.execute(
                    "INSERT INTO chat_turns "
                    "(user_id, conversation_id, turn_id, created_at, question, answer) "
                    "VALUES (%s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (user_id, conversation_id, turn_id) DO NOTHING",
                    (
                        user_id,
                        conversation_id,
                        turn_id,
                        now or datetime.now(UTC),
                        question,
                        answer,
                    ),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to store the chat turn", exc) from None

    def list_conversations(
        self, user_id: int, *, limit: int, offset: int = 0
    ) -> tuple[list[Conversation], int]:
        """An account's conversations, the last used first, and how many there are."""
        try:
            with self._pool.connection() as conn:
                (total,) = conn.execute(
                    "SELECT count(DISTINCT conversation_id) FROM chat_turns "
                    "WHERE user_id = %s AND former_key_id IS NULL",
                    (user_id,),
                ).fetchone() or (0,)
                rows = conn.execute(
                    "SELECT t.conversation_id, t.turn_id, t.question, c.turns, c.last_turn_at "
                    "FROM (SELECT min(id) AS first_id, max(id) AS last_id, count(*) AS turns, "
                    "max(created_at) AS last_turn_at FROM chat_turns "
                    "WHERE user_id = %s AND former_key_id IS NULL "
                    "GROUP BY conversation_id ORDER BY max(id) DESC LIMIT %s OFFSET %s) c "
                    "JOIN chat_turns t ON t.id = c.first_id ORDER BY c.last_id DESC",
                    (user_id, limit, offset),
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to list the conversations", exc) from None
        return [Conversation(r[0], r[1], bytes(r[2]), r[3], r[4]) for r in rows], int(total)

    def read_turns(
        self, user_id: int, conversation_id: UUID, *, limit: int, offset: int = 0
    ) -> tuple[list[Turn], int]:
        """The newest turns of a conversation in the order they were asked, and how many it has.

        *offset* skips that many of the newest.  Both are empty for a conversation that
        is not there or is somebody else's.
        """
        try:
            with self._pool.connection() as conn:
                (total,) = conn.execute(
                    "SELECT count(*) FROM chat_turns "
                    "WHERE user_id = %s AND conversation_id = %s AND former_key_id IS NULL",
                    (user_id, conversation_id),
                ).fetchone() or (0,)
                rows = conn.execute(
                    "SELECT turn_id, created_at, question, answer FROM chat_turns "
                    "WHERE user_id = %s AND conversation_id = %s AND former_key_id IS NULL "
                    "ORDER BY id DESC LIMIT %s OFFSET %s",
                    (user_id, conversation_id, limit, offset),
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to read the conversation", exc) from None
        turns = [Turn(r[0], r[1], bytes(r[2]), bytes(r[3])) for r in reversed(rows)]
        return turns, int(total)

    def delete_conversation(self, user_id: int, conversation_id: UUID) -> int:
        """Delete one conversation.  Returns how many turns it had, 0 if there is none."""
        try:
            with self._pool.connection() as conn:
                _lock_account(conn, user_id)
                deleted = conn.execute(
                    "DELETE FROM chat_turns WHERE user_id = %s AND conversation_id = %s",
                    (user_id, conversation_id),
                ).rowcount
        except psycopg.Error as exc:
            raise database_error("Failed to delete the conversation", exc) from None
        if deleted:
            audit_log("chat_delete", detail=f"user_id={user_id} turns={deleted}")
        return deleted

    def delete_all(self, user_id: int) -> int:
        """Delete every conversation of an account, those set aside too.

        Returns how many turns there were.
        """
        try:
            with self._pool.connection() as conn:
                _lock_account(conn, user_id)
                deleted = conn.execute(
                    "DELETE FROM chat_turns WHERE user_id = %s", (user_id,)
                ).rowcount
                conn.execute("DELETE FROM former_data_keys WHERE user_id = %s", (user_id,))
        except psycopg.Error as exc:
            raise database_error("Failed to delete the chats", exc) from None
        if deleted:
            audit_log("chat_delete_all", detail=f"user_id={user_id} turns={deleted}")
        return deleted

    def list_former(self, user_id: int) -> list[FormerChats]:
        """The chats of an account that wait for a forgotten password, the first to go first."""
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT k.id, "
                    "(SELECT count(*) FROM chat_turns t WHERE t.former_key_id = k.id), "
                    "k.delete_at, k.salt_m, k.kdf_algo, k.pbkdf2_iterations "
                    "FROM former_data_keys k WHERE k.user_id = %s ORDER BY k.delete_at, k.id",
                    (user_id,),
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to list the former chats", exc) from None
        return [FormerChats(r[0], r[1], r[2], bytes(r[3]), r[4], r[5]) for r in rows]

    def read_former_turns(
        self, user_id: int, key_id: int, *, limit: int, offset: int = 0
    ) -> tuple[list[FormerTurn], int]:
        """Turns set aside with one old key, the oldest first, and how many are left.

        Both are empty when the account has no such key.
        """
        try:
            with self._pool.connection() as conn:
                (total,) = conn.execute(
                    "SELECT count(*) FROM chat_turns WHERE user_id = %s AND former_key_id = %s",
                    (user_id, key_id),
                ).fetchone() or (0,)
                rows = conn.execute(
                    "SELECT conversation_id, turn_id, question, answer FROM chat_turns "
                    "WHERE user_id = %s AND former_key_id = %s ORDER BY id LIMIT %s OFFSET %s",
                    (user_id, key_id, limit, offset),
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to read the former chats", exc) from None
        return [FormerTurn(r[0], r[1], bytes(r[2]), bytes(r[3])) for r in rows], int(total)

    def restore_turns(self, session: Session, key_id: int, turns: Iterable[FormerTurn]) -> int:
        """Replace turns set aside with the same ones under the present data key.

        Each keeps its place and its date.  A turn that is not set aside with this key,
        for example because another tab was faster, is skipped, so a browser may repeat
        a call.  With the last turn the old key goes.  Returns how many turns are left.

        Raises :class:`FormerChatsGoneError` when the account has no such key and
        :class:`SessionEndedError` if the session has ended.
        """
        user_id = session.user_id
        try:
            with self._pool.connection() as conn:
                _lock_account(conn, user_id)
                _require_open(conn, session)
                # Not locked: a turn that the clean-up deletes meanwhile is skipped below.
                if (
                    conn.execute(
                        "SELECT 1 FROM former_data_keys WHERE id = %s AND user_id = %s",
                        (key_id, user_id),
                    ).fetchone()
                    is None
                ):
                    raise FormerChatsGoneError("These chats are no longer set aside.")
                for turn in turns:
                    # Deleted and written anew: the app may not change a stored turn.
                    old = conn.execute(
                        "DELETE FROM chat_turns WHERE user_id = %s AND former_key_id = %s "
                        "AND conversation_id = %s AND turn_id = %s RETURNING id, created_at",
                        (user_id, key_id, turn.conversation_id, turn.turn_id),
                    ).fetchone()
                    if old is not None:
                        conn.execute(
                            "INSERT INTO chat_turns (id, user_id, conversation_id, turn_id, "
                            "created_at, question, answer) OVERRIDING SYSTEM VALUE "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                            (
                                old[0],
                                user_id,
                                turn.conversation_id,
                                turn.turn_id,
                                old[1],
                                turn.question,
                                turn.answer,
                            ),
                        )
                (left,) = conn.execute(
                    "SELECT count(*) FROM chat_turns WHERE former_key_id = %s", (key_id,)
                ).fetchone() or (0,)
                if left == 0:
                    conn.execute("DELETE FROM former_data_keys WHERE id = %s", (key_id,))
        except psycopg.Error as exc:
            raise database_error("Failed to restore the former chats", exc) from None
        if left == 0:
            audit_log("former_chats_restored", detail=f"user_id={user_id}")
        return int(left)

    def delete_former(self, user_id: int, key_id: int) -> int:
        """Delete chats set aside, and the old key with them.  Returns how many turns."""
        try:
            with self._pool.connection() as conn:
                _lock_account(conn, user_id)
                deleted = conn.execute(
                    "DELETE FROM chat_turns WHERE user_id = %s AND former_key_id = %s",
                    (user_id, key_id),
                ).rowcount
                conn.execute(
                    "DELETE FROM former_data_keys WHERE user_id = %s AND id = %s",
                    (user_id, key_id),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to delete the former chats", exc) from None
        if deleted:
            audit_log("former_chats_delete", detail=f"user_id={user_id} turns={deleted}")
        return deleted

    def delete_expired(self, *, now: datetime | None = None) -> int:
        """Delete the chats whose old password was not remembered in time.

        Their old key goes and takes them along.  Returns how many keys; the API calls
        this once a minute.
        """
        try:
            with self._pool.connection() as conn:
                deleted = conn.execute(
                    "DELETE FROM former_data_keys WHERE delete_at <= %s",
                    (now or datetime.now(UTC),),
                ).rowcount
        except psycopg.Error as exc:
            raise database_error("Failed to delete the former chats", exc) from None
        if deleted:
            audit_log("former_chats_deleted", detail=f"keys={deleted}")
        return deleted

    def __repr__(self) -> str:
        return "ChatStore()"
