"""The schema's numbered migration files (D54).

The files are plain SQL under ``sec_generative_search/database/migrations/``, shipped in
the wheel, so the ``migrate`` job and the app read the same set.  Each is named
``NNNN_name.sql``; the versions run 1, 2, 3 … with no gap, and the highest is
the version this release expects.

A file whose first line is :data:`NO_TRANSACTION_MARK` runs outside a
transaction, for a statement PostgreSQL refuses inside one (``CREATE INDEX
CONCURRENTLY``).  Such a file holds exactly one statement, and running it again
must be safe (``IF NOT EXISTS``), because it is recorded only after it succeeds.
The runner first drops any invalid index an earlier, failed build left behind.

An applied file is never edited, not even before a release: the runner refuses
a file whose checksum changed.  Migrations are forward only.

Any other file runs in one transaction with its record, so it must not end or
start one itself (``COMMIT``, ``ROLLBACK``, ``… AND CHAIN`` and the rest):
:func:`find_transaction_control` finds such a statement before the runner
starts the file, and the runner checks the server's transaction ID after it.

Rights: a file grants the app (``sec_gs_app``) and maintenance
(``sec_gs_maintenance``) what they need on the tables, sequences and functions
it creates, and nothing more.  Never default privileges, a right on a schema or
the database, ``PUBLIC`` or another role: ``deploy/postgres/roles.sql`` resets
the database's and the schema's rights on every start, and a forgotten grant
fails at once where a forgotten restriction would not
(``tests/database/test_schema.py``).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable

from sec_generative_search.core.exceptions import DatabaseError

__all__ = [
    "NO_TRANSACTION_MARK",
    "Migration",
    "TransactionControl",
    "expected_version",
    "find_transaction_control",
    "load_migrations",
    "shipped_migrations",
]

NO_TRANSACTION_MARK = "-- migrate: no-transaction"

_FILE_NAME = re.compile(r"(?P<version>[0-9]{4})_(?P<label>[a-z0-9]+(?:_[a-z0-9]+)*)\.sql")

# The statements that end or start a transaction, by their first word.  ``ROLLBACK
# TO`` (a savepoint) is allowed; ``PREPARE`` only with ``TRANSACTION``.
_ENDS_OR_STARTS = frozenset({"ABORT", "BEGIN", "COMMIT", "END", "ROLLBACK", "START"})
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")


@dataclass(frozen=True)
class TransactionControl:
    """A statement in a migration file that ends or starts a transaction."""

    line: int
    statement: str


def find_transaction_control(text: str) -> TransactionControl | None:
    """The first statement in *text* that ends or starts a transaction, if any.

    A light scan of each statement's first words, not a parser.  It skips ``--``
    and nested ``/* */`` comments, ``'…'``, ``E'…'`` and ``"…"`` quoting and
    ``$tag$…$tag$`` bodies (a ``COMMIT`` inside a ``DO`` body is PostgreSQL's to
    refuse), and a ``BEGIN ATOMIC … END`` function body, whose ``END`` and
    semicolons belong to the ``CREATE`` statement around it.
    """
    position, length = 0, len(text)
    first: list[tuple[str, int]] = []  # the current statement's first two words
    previous = ""  # the last word read, upper case
    atomic = 0  # inside BEGIN ATOMIC: 1 plus the CASE … END pairs still open
    while position < length:
        char = text[position]
        if text.startswith("--", position):
            end = text.find("\n", position)
            position = length if end < 0 else end
        elif text.startswith("/*", position):
            position = _skip_block_comment(text, position)
        elif char in "'\"":
            position = _skip_quoted(text, position, char, backslash=False)
        elif char == "$" and (tag := _DOLLAR_TAG.match(text, position)) is not None:
            end = text.find(tag.group(), tag.end())
            position = length if end < 0 else end + len(tag.group())
        elif char == ";":
            if not atomic:
                found = _controls(first, complete=True)
                if found is not None:
                    return found
                first = []
            position += 1
        elif (word := _WORD.match(text, position)) is not None:
            upper = word.group().upper()
            position = word.end()
            if upper == "E" and text.startswith("'", position):
                position = _skip_quoted(text, position, "'", backslash=True)
                continue
            if atomic:
                atomic += 1 if upper == "CASE" else -1 if upper == "END" else 0
            elif upper == "ATOMIC" and previous == "BEGIN" and len(first) > 1:
                atomic = 1
            elif len(first) < 2:
                first.append((upper, text.count("\n", 0, word.start()) + 1))
                found = _controls(first, complete=False)
                if found is not None:
                    return found
            previous = upper
        else:
            position += 1
    return _controls(first, complete=True)


def _controls(first: list[tuple[str, int]], *, complete: bool) -> TransactionControl | None:
    """Whether a statement whose first words are *first* ends or starts a transaction.

    *complete* is false while the statement may still have a second word to read.
    """
    if not first:
        return None
    word, line = first[0]
    second = first[1][0] if len(first) > 1 else None
    if second is None and not complete and word in {"PREPARE", "ROLLBACK"}:
        return None  # decided by the next word
    if word == "PREPARE":
        return TransactionControl(line, "PREPARE TRANSACTION") if second == "TRANSACTION" else None
    if word == "ROLLBACK" and second == "TO":
        return None  # back to a savepoint, inside the file's own transaction
    if word in _ENDS_OR_STARTS:
        return TransactionControl(line, word)
    return None


def _skip_block_comment(text: str, position: int) -> int:
    """The position after the ``/* … */`` comment at *position*; they nest."""
    depth = 0
    while position < len(text):
        if text.startswith("/*", position):
            depth += 1
            position += 2
        elif text.startswith("*/", position):
            depth -= 1
            position += 2
            if depth == 0:
                return position
        else:
            position += 1
    return position


def _skip_quoted(text: str, position: int, quote: str, *, backslash: bool) -> int:
    """The position after the quoted text opening at *position*.

    A doubled quote stays inside; with *backslash* (``E'…'``) so does ``\\'``.
    """
    position += 1
    while position < len(text):
        char = text[position]
        if backslash and char == "\\":
            position += 2
        elif char == quote:
            if text.startswith(quote * 2, position):
                position += 2
            else:
                return position + 1
        else:
            position += 1
    return position


@dataclass(frozen=True)
class Migration:
    """One migration file: its version, file name, exact bytes and their SHA-256."""

    version: int
    name: str
    body: bytes
    checksum: str
    transactional: bool


def shipped_migrations() -> Traversable:
    """The folder of migration files inside the installed package."""
    return resources.files("sec_generative_search").joinpath("database").joinpath("migrations")


def load_migrations(directory: Traversable | None = None) -> tuple[Migration, ...]:
    """Read every migration file in version order, or refuse the folder.

    Refuses a name that is not ``NNNN_name.sql``, a version that repeats or
    leaves a gap, a file that is not UTF-8, and an empty file.
    """
    folder = shipped_migrations() if directory is None else directory
    migrations: list[Migration] = []
    for entry in sorted(folder.iterdir(), key=lambda item: item.name):
        match = _FILE_NAME.fullmatch(entry.name)
        if match is None or not entry.is_file():
            raise DatabaseError(
                "The migrations folder holds something that is not a migration file.",
                details=f"{entry.name}: expected NNNN_name.sql (lowercase name).",
            )
        body = entry.read_bytes()
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            raise DatabaseError("A migration file is not UTF-8.", details=entry.name) from None
        if not text.strip():
            raise DatabaseError("A migration file is empty.", details=entry.name)
        migrations.append(
            Migration(
                version=int(match["version"]),
                name=entry.name,
                body=body,
                checksum=hashlib.sha256(body).hexdigest(),
                transactional=text.splitlines()[0].strip() != NO_TRANSACTION_MARK,
            )
        )
    for expected, migration in enumerate(migrations, start=1):
        if migration.version != expected:
            raise DatabaseError(
                "The migration versions must run 1, 2, 3 … without a gap or a repeat.",
                details=f"{migration.name}: expected version {expected:04d}.",
            )
    return tuple(migrations)


def expected_version(directory: Traversable | None = None) -> int:
    """The schema version this release expects: its highest migration file (0 if none)."""
    migrations = load_migrations(directory)
    return migrations[-1].version if migrations else 0
