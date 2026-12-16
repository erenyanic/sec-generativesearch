"""The schema's numbered migration files (D54).

The files are plain SQL under ``sec_generative_search/database/migrations/``, shipped in
the wheel, so the ``migrate`` job and the app read the same set.  Each is named
``NNNN_name.sql``; the versions run 1, 2, 3 … with no gap, and the highest is
the version this release expects.

A file whose first line is :data:`NO_TRANSACTION_MARK` runs outside a
transaction, for a statement PostgreSQL refuses inside one (``CREATE INDEX
CONCURRENTLY``).  Such a file holds exactly one statement, and running it again
must be safe, because it is recorded only after it succeeds.

An applied file is never edited, not even before a release: the runner refuses
a file whose checksum changed.  Migrations are forward only.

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
    "expected_version",
    "load_migrations",
    "shipped_migrations",
]

NO_TRANSACTION_MARK = "-- migrate: no-transaction"

_FILE_NAME = re.compile(r"(?P<version>[0-9]{4})_(?P<label>[a-z0-9]+(?:_[a-z0-9]+)*)\.sql")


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
