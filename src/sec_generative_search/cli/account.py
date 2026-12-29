"""``sec-rag account``: the account commands that run on the server (D1).

- ``sec-rag account first-admin <username>`` prints the first admin's one-time
  enrolment link.  It refuses once any admin exists.
- ``sec-rag account recover <username>`` unlocks one existing account and
  prints a link to set its password again.  It acts on that account only and
  never changes its role.
- ``sec-rag account unlock <username>`` ends a lock after too many failed
  sign-ins and changes nothing else.  It is the way back for a locked-out admin,
  who is not exempt from the limits (D4).

The link goes to standard output and nowhere else: never to a log line, the
audit trail included.  Run the commands with ``docker compose exec``, whose
output the container engine does not log.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated
from urllib.parse import urlsplit

import typer

from sec_generative_search.cli._common import print_error
from sec_generative_search.core.exceptions import (
    AccountDisabledError,
    AccountExistsError,
    AccountNotFoundError,
    AdminExistsError,
    ConfigurationError,
    DatabaseError,
)
from sec_generative_search.core.user_auth import USERNAME_PATTERN, normalise_username

if TYPE_CHECKING:
    from sec_generative_search.database.users import EnrolmentLink, UserStore

__all__ = ["account_app"]

account_app = typer.Typer(
    name="account",
    help="Create the first admin, and unlock or recover an account, on the server.",
    no_args_is_help=True,
)


def _username(value: str) -> str:
    value = normalise_username(value)
    # ``fullmatch``: ``$`` alone would let a trailing newline through.
    if re.fullmatch(USERNAME_PATTERN, value) is None:
        raise typer.BadParameter(
            "Use 1 to 64 letters, digits, '.', '_', '+', '@' or '-', "
            "starting with a letter or digit."
        )
    return value


def _base_url(value: str | None) -> str | None:
    """The installation's origin: a scheme and a host, nothing after them."""
    if value is None:
        return None
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.path not in {"", "/"}
        or parts.query
        or parts.fragment
    ):
        raise typer.BadParameter("Give an address such as https://sec.example.com.")
    return f"{parts.scheme}://{parts.netloc}"


_Username = Annotated[
    str, typer.Argument(help="The account's username.", callback=_username, show_default=False)
]
_BaseUrl = Annotated[
    str | None,
    typer.Option(
        "--url",
        help="The installation's address, to print a complete link.",
        callback=_base_url,
        show_default=False,
    ),
]


def _run[T](label: str, action: Callable[[UserStore], T]) -> T:
    # Imported here: no other command's start-up needs the user store.
    from sec_generative_search.database.metadata import MetadataRegistry
    from sec_generative_search.database.users import UserStore

    try:
        return action(UserStore(MetadataRegistry()))
    except AdminExistsError as exc:
        print_error(label, exc.message, hint="Ask an existing admin for an invitation.")
    except AccountExistsError as exc:
        print_error(label, exc.message, hint="Choose another username.")
    except AccountNotFoundError as exc:
        print_error(label, exc.message, hint="Check the spelling.")
    except AccountDisabledError as exc:
        print_error(label, exc.message, hint="An admin can enable it on the Admin page.")
    except (ConfigurationError, DatabaseError) as exc:
        print_error(label, exc.message, details=exc.details)
    raise typer.Exit(code=1)


def _print_link(link: EnrolmentLink, base_url: str | None) -> None:
    expires = datetime.fromtimestamp(link.expires_at, UTC).strftime("%Y-%m-%d %H:%M UTC")
    # ``typer.echo``, not Rich: Rich wraps a long line, which would break the link.
    typer.echo(f"One-time link for {link.username} ({link.role.value}), valid until {expires}:")
    typer.echo(f"{base_url or ''}{link.path}")
    if base_url is None:
        typer.echo("Add your installation's address in front of it, or pass --url.")


@account_app.command("first-admin")
def first_admin(username: _Username, url: _BaseUrl = None) -> None:
    """Print the first admin's one-time enrolment link.

    Refuses once any admin exists. Running it again before the link is used
    replaces the earlier link.
    """
    link = _run("First admin refused", lambda store: store.invite_first_admin(username))
    _print_link(link, url)


@account_app.command("recover")
def recover(username: _Username, url: _BaseUrl = None) -> None:
    """Unlock one account and print a link to set its password again.

    The old password and vault stay until the link is used. Using it empties the
    vault. The stored chats, which only the old password opens, wait 30 days for it
    and are then deleted.
    """
    link = _run("Recovery refused", lambda store: store.recover(username))
    _print_link(link, url)
    typer.echo(
        "Using the link empties this account's vault (its stored provider keys) and "
        "locks its stored chats, which are deleted after 30 days."
    )


@account_app.command("unlock")
def unlock(username: _Username) -> None:
    """End one account's lock after too many failed sign-ins.

    The password, the vault and the role stay as they are.
    """

    def action(store: UserStore) -> None:
        record = store.get_by_username(username)
        if record is None:
            raise AccountNotFoundError("No account has this username.")
        store.unlock(record.id)

    _run("Unlock refused", action)
    typer.echo(f"{username} can sign in again, with the same password.")
