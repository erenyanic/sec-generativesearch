"""``sec-rag migrate``, the ``migrate`` job's command (D54; WI-1.2).

The runner itself is tested against PostgreSQL in ``tests/database/test_migrate.py``;
here it is replaced, so these tests need no server.
"""

from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from sec_generative_search.cli.main import app
from sec_generative_search.config.settings import DatabaseSettings, reload_settings
from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError
from sec_generative_search.database import migrate as runner
from sec_generative_search.database.migrate import MigrationRun

pytestmark = pytest.mark.decision("D54")

_cli = CliRunner()


def test_it_applies_the_pending_files_with_the_database_settings(
    monkeypatch: pytest.MonkeyPatch, clean_env: pytest.MonkeyPatch
) -> None:
    clean_env.setenv("DB_HOST", "db")
    clean_env.setenv("DB_ROLE", "sec_gs_owner")
    clean_env.setenv("DB_PASSWORD_FILE", "/run/secrets/db_owner_password")
    reload_settings()
    seen: list[DatabaseSettings] = []

    def fake(settings: DatabaseSettings, **_: Any) -> MigrationRun:
        seen.append(settings)
        return MigrationRun(applied=("0001_schema_version_read.sql",), version=1)

    monkeypatch.setattr(runner, "run_migrations", fake)
    result = _cli.invoke(app, ["migrate"])
    assert result.exit_code == 0, result.output
    assert "applied  0001_schema_version_read.sql" in result.output
    assert "Schema at version 1." in result.output
    assert [(s.host, s.role) for s in seen] == [("db", "sec_gs_owner")]


@pytest.mark.parametrize(
    "error",
    [
        ConfigurationError("The migrate job must run as the owner.", details="Set DB_ROLE."),
        DatabaseError("An applied migration file has changed.", details="0001_x.sql"),
    ],
    ids=["configuration", "database"],
)
def test_a_refusal_exits_1_with_the_message(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def refuse(*_: Any, **__: Any) -> MigrationRun:
        raise error

    monkeypatch.setattr(runner, "run_migrations", refuse)
    result = _cli.invoke(app, ["migrate"])
    assert result.exit_code == 1
    assert "Migration refused" in result.output
    assert str(getattr(error, "message", "")) in " ".join(result.output.split())


def test_without_a_host_it_refuses(clean_env: pytest.MonkeyPatch) -> None:
    reload_settings()
    result = _cli.invoke(app, ["migrate"])
    assert result.exit_code == 1
    assert "set DB_HOST" in result.output
