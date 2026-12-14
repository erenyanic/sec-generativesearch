"""Shared fixtures for the database test package.

These fixtures isolate every test to a fresh SQLite file under
``tmp_path`` and provide a deterministic :class:`FilingIdentifier`
seed for registration-based tests.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from sec_generative_search.config.settings import DatabaseSettings
from sec_generative_search.core.types import FilingIdentifier

_ROLES_SQL = Path(__file__).resolve().parents[2] / "deploy" / "postgres" / "roles.sql"
_POSTGRES_FLAG = "SEC_GS_TEST_POSTGRES"


@dataclass(frozen=True)
class PostgresDatabase:
    """A throwaway database with its own three roles, made by the role script."""

    host: str
    port: int
    name: str
    owner: str
    app: str
    maintenance: str
    password_file: Path

    @property
    def password(self) -> str:
        return self.password_file.read_text(encoding="utf-8")

    def connect(self, role: str) -> psycopg.Connection:
        return psycopg.connect(
            host=self.host, port=self.port, dbname=self.name, user=role, password=self.password
        )

    def settings(self, role: str | None = None) -> DatabaseSettings:
        return DatabaseSettings(
            host=self.host,
            port=self.port,
            name=self.name,
            role=role or self.app,
            password_file=str(self.password_file),
        )

    def run_role_script(self) -> subprocess.CompletedProcess[str]:
        """The shipped file as its header says to run it, with this database's role names."""
        psql = shutil.which("psql")
        assert psql is not None, "the PostgreSQL tests need psql"
        shipped = _ROLES_SQL.read_text(encoding="utf-8")
        return subprocess.run(  # noqa: S603 — a fixed command
            [psql, "-X", "-q", "-1", "-v", "ON_ERROR_STOP=1", "-d", self.name, "-f", "-"],
            input=shipped.replace("sec_gs_", f"{self.name}_"),
            capture_output=True,
            text=True,
            check=False,
        )


@pytest.fixture(scope="session")
def postgres_admin() -> Iterator[psycopg.Connection]:
    """A superuser's connection to a throwaway server, from libpq's ``PG*`` variables.

    Skips unless ``SEC_GS_TEST_POSTGRES=1``, which CI's ``postgres`` job sets: the
    fixtures create and drop roles, so they never touch a server by accident.  With
    the flag, a server that cannot be reached fails; it is never a skip.
    """
    if os.environ.get(_POSTGRES_FLAG) != "1":
        pytest.skip(f"needs a throwaway PostgreSQL server ({_POSTGRES_FLAG}=1; README, Testing)")
    with psycopg.connect(autocommit=True) as conn:
        yield conn


@pytest.fixture(scope="module")
def postgres_database(
    postgres_admin: psycopg.Connection, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[PostgresDatabase]:
    """A database of its own per module and worker: roles belong to the whole server,
    so parallel workers need different role names, not only different databases."""
    tag = f"t{secrets.token_hex(6)}"
    password_file = tmp_path_factory.mktemp("postgres") / "password"
    password_file.write_text(secrets.token_hex(16), encoding="utf-8")
    database = PostgresDatabase(
        host=postgres_admin.info.host,
        port=postgres_admin.info.port,
        name=tag,
        owner=f"{tag}_owner",
        app=f"{tag}_app",
        maintenance=f"{tag}_maintenance",
        password_file=password_file,
    )
    roles = (database.app, database.maintenance, database.owner)
    postgres_admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(tag)))
    try:
        result = database.run_role_script()
        assert result.returncode == 0, result.stderr
        for role in roles:
            postgres_admin.execute(
                sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(database.password)
                )
            )
        yield database
    finally:
        postgres_admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(tag)))
        for role in roles:
            postgres_admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> str:
    """Isolated SQLite database path inside pytest's tmp directory.

    Each test receives a unique temporary directory, so databases never
    collide or persist between runs.
    """
    return str(tmp_path / "test_metadata.sqlite")


@pytest.fixture
def sample_filing_id() -> FilingIdentifier:
    """A realistic AAPL 10-K :class:`FilingIdentifier` with a synthetic accession.

    Ticker and form type are upper-cased by ``FilingIdentifier.__post_init__``
    — tests rely on that invariant, so the literal strings here mirror the
    canonical form.
    """
    return FilingIdentifier(
        ticker="AAPL",
        form_type="10-K",
        filing_date=date(2023, 11, 3),
        accession_number="0000320193-23-000077",
    )
