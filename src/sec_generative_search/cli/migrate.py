"""``sec-rag migrate``: the ``migrate`` job's command (D54).

The only path that changes the schema.  It runs as the database's owner role
(``DB_ROLE`` and ``DB_PASSWORD_FILE`` pointed at the owner), applies the
pending numbered SQL files and exits; the app never migrates and refuses to
start on another version.  The Compose stack runs it on every ``up``, before
the API.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.markup import escape

from sec_generative_search.cli._common import print_error
from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError

__all__ = ["migrate"]

console = Console()


def migrate() -> None:
    """Apply the pending schema migrations to PostgreSQL, as the owner role."""
    # Imported here: psycopg is not needed by any other command's start-up.
    from sec_generative_search.database.migrate import run_migrations

    try:
        run = run_migrations(get_settings().database)
    except (ConfigurationError, DatabaseError) as exc:
        print_error("Migration refused", exc.message, details=exc.details)
        raise typer.Exit(code=1) from None
    for name in run.applied:
        console.print(f"applied  {escape(name)}")
    console.print(f"Schema at version {run.version}.")
